"""Multimodal inference orchestration with temperature calibration, strict provenance, and RunStore persistence."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional
import uuid

import numpy as np
import torch

from app.db.repository import RunStore
from app.services.model_loader import LoadedModelBundle
from app.services.model_manager import ModelManager
from app.services.replay_service import ReplayService
from app.services.sensor_health_service import SensorHealthService
from infera_core.constants import CLASS_NAMES, COUNT_BUCKETS, SENSOR_ORDER
from infera_core.enums import InferenceMode
from infera_core.models import (
    apply_temperature,
    compute_scene_uncertainty,
    compute_uncertainty_decomposition,
)
from infera_core.preprocessing import prepare_model_batch
from infera_core.provenance import build_inference_provenance


class ModelNotReadyError(RuntimeError):
    """Raised when no verified model bundle is loaded (e.g. degraded_unloaded standby)."""


class InvalidInferenceRequestError(ValueError):
    """Raised on malformed inference parameters or unsupported modes."""


def execute_model_pass(
    bundle: LoadedModelBundle,
    tensors: Dict[str, np.ndarray],
    health_info: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Run one calibrated PyTorch forward pass + provenance builder under torch.inference_mode()."""
    t0 = time.perf_counter()
    batch = prepare_model_batch(tensors, health_info, bundle.normalization, bundle.device)
    with torch.inference_mode():
        out = bundle.model(batch)
        logits_np = out["logits"][0].detach().cpu().numpy()
        alphas_np = out["alphas"][0].detach().cpu().numpy()
        has_evidence = bool(out["has_evidence"][0].item())
        branch_raw = out.get("branch_logits") or {}
        branch_logits_np = {
            s: branch_raw[s][0].detach().cpu().numpy()
            for s in SENSOR_ORDER
            if s in branch_raw
        }
        member_tensor = out.get("member_probs")
        member_probs_np = (
            member_tensor[:, 0].detach().cpu().numpy()
            if member_tensor is not None
            else None
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    temperature = float(bundle.calibration.get("temperature", 1.0))
    abstain_threshold = float(bundle.calibration.get("abstain_uncertainty_threshold", 0.92))

    cal_probs = apply_temperature(logits_np, temperature)
    branch_cal_probs = {
        s: apply_temperature(b_log, temperature)
        for s, b_log in branch_logits_np.items()
    }
    scene_uncertainty = float(compute_scene_uncertainty(cal_probs[None])[0])
    branch_disagreements, uncertainty_decomposition = compute_uncertainty_decomposition(
        cal_probs=cal_probs,
        branch_cal_probs=branch_cal_probs,
        alphas=alphas_np,
        sensor_health=health_info,
        has_evidence=has_evidence,
        member_probs=member_probs_np,
    )

    decision, abstain_reason, support_tier, scene_state, sensor_status = build_inference_provenance(
        cal_probs=cal_probs,
        scene_uncertainty=scene_uncertainty,
        has_evidence=has_evidence,
        alphas=alphas_np,
        sensor_health=health_info,
        abstain_threshold=abstain_threshold,
        branch_disagreements=branch_disagreements,
    )

    return {
        "decision": decision,
        "abstain_reason": abstain_reason,
        "support_tier": support_tier,
        "uncertainty_score": round(scene_uncertainty, 4),
        "uncertainty_decomposition": uncertainty_decomposition,
        "scene_state": scene_state,
        "sensor_status": sensor_status,
        "latency_ms": latency_ms,
        "has_evidence": has_evidence,
    }


class InferenceService:
    """
    Executes single-sample multimodal inference with optional failure masks,
    seeded sensor corruptions, baseline counterfactual comparison, and DB persistence.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        replay_service: ReplayService,
        sensor_health_service: SensorHealthService,
        run_store: Optional[RunStore] = None,
    ):
        self.model_manager = model_manager
        self.replay = replay_service
        self.sensor_health = sensor_health_service
        self.run_store = run_store

    def run_inference(
        self,
        sample_id: str,
        availability_mask: Optional[Dict[str, Any]] = None,
        failure_mask: Optional[Dict[str, Any]] = None,
        corruption_preset: Optional[Dict[str, Any]] = None,
        mode: str = InferenceMode.ACCURACY_FIRST.value,
        compare_baseline: bool = True,
        session_key: str = "default",
        seed: int = 42,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """Run calibrated multimodal inference on a held-out replay sample cleanly."""
        try:
            canon_mode = InferenceMode(str(mode or InferenceMode.ACCURACY_FIRST.value).strip().lower())
        except ValueError as exc:
            raise InvalidInferenceRequestError(
                f"Unsupported inference mode '{mode}'; expected 'accuracy_first' or 'fast'."
            ) from exc

        bundle = self.model_manager.get_active_bundle()
        if bundle is None:
            raise ModelNotReadyError(
                "No verified model bundle is currently active (model runtime is in degraded_unloaded standby)."
            )

        entry = self.replay.get_sample_entry(sample_id)
        forced_unavail, requested_availability = self.sensor_health.normalize_forced_unavailable(
            availability_mask=availability_mask,
            failure_mask=failure_mask,
        )

        tensors, health_info, applied_corr = self.sensor_health.assess_sample(
            sample_id=entry["sample_id"],
            health_cfg=bundle.health_thresholds,
            forced_unavailable=forced_unavail,
            corruption_spec=corruption_preset,
            session_key=session_key,
            seed=seed,
            update_prev=True,
        )

        primary = execute_model_pass(bundle, tensors, health_info)

        has_fault_injection = any(forced_unavail.values()) or bool(applied_corr)
        baseline_snapshot: Optional[Dict[str, Any]] = None
        if compare_baseline and has_fault_injection:
            base_tensors, base_health, _ = self.sensor_health.assess_sample(
                sample_id=entry["sample_id"],
                health_cfg=bundle.health_thresholds,
                forced_unavailable=None,
                corruption_spec=None,
                session_key=session_key,
                seed=seed,
                update_prev=False,
            )
            base_out = execute_model_pass(bundle, base_tensors, base_health)
            baseline_snapshot = {
                "decision": base_out["decision"],
                "abstain_reason": base_out["abstain_reason"],
                "support_tier": base_out["support_tier"],
                "uncertainty_score": base_out["uncertainty_score"],
                "uncertainty_decomposition": base_out["uncertainty_decomposition"],
                "latency_ms": base_out["latency_ms"],
                "scene_state": base_out["scene_state"],
                "sensor_status": base_out["sensor_status"],
            }

        run_id = f"run_{uuid.uuid4().hex[:12]}"
        payload: Dict[str, Any] = {
            "run_id": run_id,
            "sample_id": entry["sample_id"],
            "drive_id": entry["drive_id"],
            "timestamp": float(entry.get("anchor_timestamp", 0.0)),
            "model_ref": bundle.model_ref,
            "calibration_ref": bundle.calibration_ref,
            "model_source": bundle.resolved.source_kind,
            "mode": canon_mode.value,
            "decision": primary["decision"],
            "abstain_reason": primary["abstain_reason"],
            "support_tier": primary["support_tier"],
            "uncertainty_score": primary["uncertainty_score"],
            "uncertainty_decomposition": primary["uncertainty_decomposition"],
            "latency_ms": primary["latency_ms"],
            "requested_availability_mask": requested_availability,
            "corruption_preset": applied_corr,
            "scene_state": primary["scene_state"],
            "sensor_status": primary["sensor_status"],
            "baseline": baseline_snapshot,
            "ground_truth": entry.get("ground_truth", {}),
            "class_names": list(CLASS_NAMES),
            "count_buckets": list(COUNT_BUCKETS),
            "label_provenance": "LiDAR-annotated object reference (held-out replay verification)",
        }

        if persist and self.run_store is not None:
            self.run_store.save_inference_run(payload)

        return payload

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        if self.run_store is None:
            return None
        return self.run_store.get_run(run_id)

    def get_provenance(self, run_id: str) -> Optional[Dict[str, Any]]:
        if self.run_store is None:
            return None
        return self.run_store.get_provenance(run_id)

    def list_runs(
        self,
        drive_id: Optional[str] = None,
        sample_id: Optional[str] = None,
        decision: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Dict[str, Any]]:
        if self.run_store is None:
            return []
        return self.run_store.list_runs(
            drive_id=drive_id, sample_id=sample_id, decision=decision, limit=limit, offset=offset
        )

    def compare_models(
        self,
        challenger_ref: str,
        artifact_name: Optional[str] = None,
        sample_id: Optional[str] = None,
        availability_mask: Optional[Dict[str, Any]] = None,
        failure_mask: Optional[Dict[str, Any]] = None,
        corruption_preset: Optional[Dict[str, Any]] = None,
        session_key: str = "compare",
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Run active champion vs. verified challenger side-by-side on identical sample & fault setup."""
        import gc

        active_bundle = self.model_manager.get_active_bundle()
        if active_bundle is None:
            raise ModelNotReadyError("No active model bundle is loaded to serve as comparison champion.")

        if sample_id:
            entry = self.replay.get_sample_entry(sample_id)
        else:
            listed = self.replay.list_samples(limit=1)
            if not listed["samples"]:
                raise InvalidInferenceRequestError("No replay samples available for comparison.")
            entry = self.replay.get_sample_entry(listed["samples"][0]["sample_id"])

        forced_unavail, requested_availability = self.sensor_health.normalize_forced_unavailable(
            availability_mask=availability_mask,
            failure_mask=failure_mask,
        )
        tensors, health_info, applied_corr = self.sensor_health.assess_sample(
            sample_id=entry["sample_id"],
            health_cfg=active_bundle.health_thresholds,
            forced_unavailable=forced_unavail,
            corruption_spec=corruption_preset,
            session_key=session_key,
            seed=seed,
            update_prev=False,
        )

        target_artifact = artifact_name or active_bundle.resolved.artifact_name
        challenger = self.model_manager.load_challenger_bundle(target_artifact, challenger_ref)
        try:
            active_out = execute_model_pass(active_bundle, tensors, health_info)
            # Re-assess health under challenger thresholds if they differ cleanly
            ch_tensors, ch_health, _ = self.sensor_health.assess_sample(
                sample_id=entry["sample_id"],
                health_cfg=challenger.health_thresholds,
                forced_unavailable=forced_unavail,
                corruption_spec=corruption_preset,
                session_key=session_key,
                seed=seed,
                update_prev=False,
            )
            challenger_out = execute_model_pass(challenger, ch_tensors, ch_health)
            ch_meta = {
                "model_ref": challenger.model_ref,
                "calibration_ref": challenger.calibration_ref,
                "model_source": challenger.resolved.source_kind,
                "architecture": challenger.model_config.get("architecture"),
            }
        finally:
            del challenger
            gc.collect()

        gate_deltas = {
            s: round(
                float(challenger_out["sensor_status"][s]["gate_weight"])
                - float(active_out["sensor_status"][s]["gate_weight"]),
                4,
            )
            for s in SENSOR_ORDER
        }
        class_diffs = {
            cname: {
                "active_bucket": active_out["scene_state"][cname]["count_bucket"],
                "challenger_bucket": challenger_out["scene_state"][cname]["count_bucket"],
                "changed": (
                    active_out["scene_state"][cname]["count_bucket"]
                    != challenger_out["scene_state"][cname]["count_bucket"]
                ),
            }
            for cname in CLASS_NAMES
        }

        return {
            "sample_id": entry["sample_id"],
            "drive_id": entry["drive_id"],
            "requested_availability_mask": requested_availability,
            "corruption_preset": applied_corr,
            "active": {
                "model_ref": active_bundle.model_ref,
                "calibration_ref": active_bundle.calibration_ref,
                "model_source": active_bundle.resolved.source_kind,
                "architecture": active_bundle.model_config.get("architecture"),
                **active_out,
            },
            "challenger": {**ch_meta, **challenger_out},
            "deltas": {
                "uncertainty_delta": round(
                    float(challenger_out["uncertainty_score"]) - float(active_out["uncertainty_score"]), 4
                ),
                "latency_delta_ms": round(
                    float(challenger_out["latency_ms"]) - float(active_out["latency_ms"]), 3
                ),
                "decision_changed": active_out["decision"] != challenger_out["decision"],
                "gate_deltas": gate_deltas,
                "class_changes": class_diffs,
            },
        }
