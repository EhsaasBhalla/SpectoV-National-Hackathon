"""Multimodal inference orchestration with temperature calibration, missing-sensor reconstruction, temporal history, revalidation, and DB persistence."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
import uuid

import numpy as np
import torch

from app.db.repository import RunStore
from app.services._cache import BoundedLRU
from app.services.explanation_service import build_situation_summary
from app.services.model_loader import LoadedModelBundle
from app.services.model_manager import ModelManager
from app.services.replay_service import ReplayService
from app.services.sensor_health_service import SensorHealthService
from app.services.temporal_context import TemporalContextStore
from infera_core.domains.pack import DomainPack
from infera_core.domains.registry import DomainPackRegistry, get_default_domain_registry
from infera_core.enums import InferenceMode
from infera_core.modalities.handlers import ModalityHandlerRegistry, get_default_modality_registry
from infera_core.models import (
    apply_temperature,
    compute_scene_uncertainty,
    compute_uncertainty_decomposition,
)
from infera_core.preprocessing import prepare_model_batch
from infera_core.provenance import build_inference_provenance
from infera_core.reconstructor import (
    compare_reconstructed_to_observed,
    extract_sensor_descriptors,
    reconstruct_missing_modalities,
)


class ModelNotReadyError(RuntimeError):
    """Raised when no verified model bundle is loaded (e.g. degraded_unloaded standby)."""


class InvalidInferenceRequestError(ValueError):
    """Raised on malformed inference parameters or unsupported modes."""


def execute_model_pass(
    bundle: LoadedModelBundle,
    tensors: Dict[str, np.ndarray],
    health_info: Dict[str, Dict[str, Any]],
    history_snapshots: Optional[List[Dict[str, Any]]] = None,
    calibration_residuals: Optional[Dict[str, Dict[str, Any]]] = None,
    pending_reconstructions: Optional[Dict[str, Dict[str, Any]]] = None,
    pending_latents: Optional[Dict[str, np.ndarray]] = None,
    timestamp: float = 0.0,
    *,
    modality_registry: Optional[ModalityHandlerRegistry] = None,
) -> Dict[str, Any]:
    """Run one calibrated PyTorch forward pass + cross-modal reconstruction + 4-state provenance builder."""
    t0 = time.perf_counter()
    pack: DomainPack = getattr(bundle, "domain_pack", None) or get_default_domain_registry().get("cmht")
    mreg = modality_registry or get_default_modality_registry()
    sensor_order = pack.sensor_order
    target_sz = int(bundle.model_config.get("image_size", 64))
    batch = prepare_model_batch(
        tensors,
        health_info,
        bundle.normalization,
        bundle.device,
        target_image_size=target_sz,
        domain_pack=pack,
        modality_registry=mreg,
    )
    with torch.inference_mode():
        out = bundle.model(batch)
        logits_np = out["logits"][0].detach().cpu().numpy()
        alphas_np = out["alphas"][0].detach().cpu().numpy()
        has_evidence = bool(out["has_evidence"][0].item())
        branch_raw = out.get("branch_logits") or {}
        branch_logits_np = {
            s: branch_raw[s][0].detach().cpu().numpy()
            for s in sensor_order
            if s in branch_raw
        }
        proj_raw = out.get("proj_embs") or {}
        proj_embs_np = {
            s: proj_raw[s][0].detach().cpu().numpy()
            for s in sensor_order
            if s in proj_raw
        }
        recon_desc_raw = out.get("recon_descs") or {}
        recon_descs_np = {
            s: recon_desc_raw[s][0].detach().cpu().numpy()
            for s in sensor_order
            if s in recon_desc_raw
        } or None
        recon_lat_raw = out.get("recon_latents") or {}
        recon_latents_np = {
            s: recon_lat_raw[s][0].detach().cpu().numpy()
            for s in sensor_order
            if s in recon_lat_raw
        } or None
        member_tensor = out.get("member_probs")
        member_probs_np = (
            member_tensor[:, 0].detach().cpu().numpy()
            if member_tensor is not None
            else None
        )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    temperature = float(bundle.calibration.get("temperature", 1.0))
    abstain_threshold = float(bundle.calibration.get("abstain_uncertainty_threshold", 0.92))
    class_logit_bias = bundle.calibration.get("class_logit_bias")
    ev_flag = np.array([has_evidence], dtype=bool)

    cal_probs = apply_temperature(
        logits_np,
        temperature,
        class_logit_bias=class_logit_bias,
        has_evidence=ev_flag,
    )
    branch_cal_probs = {
        s: apply_temperature(
            b_log,
            temperature,
            class_logit_bias=class_logit_bias,
            has_evidence=ev_flag,
        )
        for s, b_log in branch_logits_np.items()
    }
    member_cal_probs_np = None
    member_weights_np = None
    if member_probs_np is not None and member_probs_np.ndim == 3:
        member_logits = np.log(np.clip(member_probs_np, 1e-7, 1.0))
        ev_members = np.full(member_probs_np.shape[0], has_evidence, dtype=bool)
        member_cal_probs_np = apply_temperature(
            member_logits,
            temperature,
            class_logit_bias=class_logit_bias,
            has_evidence=ev_members,
        )
        raw_w = getattr(bundle.model, "weights", None)
        if raw_w is not None:
            member_weights_np = raw_w.detach().cpu().numpy()

    scene_uncertainty = float(compute_scene_uncertainty(cal_probs[None])[0])
    branch_disagreements, uncertainty_decomposition = compute_uncertainty_decomposition(
        cal_probs=cal_probs,
        branch_cal_probs=branch_cal_probs,
        alphas=alphas_np,
        sensor_health=health_info,
        has_evidence=has_evidence,
        member_probs=member_cal_probs_np,
        sensor_order=sensor_order,
        member_weights=member_weights_np,
    )

    descriptors = extract_sensor_descriptors(
        tensors=tensors,
        health_info=health_info,
        branch_cal_probs=branch_cal_probs,
        proj_embs=proj_embs_np,
        domain_pack=pack,
        modality_registry=mreg,
    )

    # Check if any previously reconstructed missing sensor has just returned as HEALTHY & OBSERVED
    revalidation_results: Dict[str, Dict[str, Any]] = {}
    if pending_reconstructions:
        for sid, pending_rec in pending_reconstructions.items():
            h_s = health_info.get(sid, {})
            if (
                h_s.get("available")
                and str(h_s.get("state", "")).upper() in ("HEALTHY", "RECOVERING")
                and descriptors.get(sid, {}).get("observed")
            ):
                revalidation_results[sid] = compare_reconstructed_to_observed(
                    pending_rec,
                    descriptors[sid],
                    predicted_latent=(pending_latents or {}).get(sid),
                    observed_latent=proj_embs_np.get(sid),
                    domain_pack=pack,
                )

    reconstruction = reconstruct_missing_modalities(
        descriptors=descriptors,
        health_info=health_info,
        alphas=alphas_np,
        cal_probs=cal_probs,
        has_evidence=has_evidence,
        history_snapshots=history_snapshots,
        calibration_residuals=calibration_residuals,
        timestamp=timestamp,
        neural_recon_descs=recon_descs_np,
        neural_recon_latents=recon_latents_np,
        domain_pack=pack,
    )

    decision, abstain_reason, support_tier, scene_state, sensor_status = build_inference_provenance(
        cal_probs=cal_probs,
        scene_uncertainty=scene_uncertainty,
        has_evidence=has_evidence,
        alphas=alphas_np,
        sensor_health=health_info,
        abstain_threshold=abstain_threshold,
        branch_disagreements=branch_disagreements,
        reconstructed_modalities=reconstruction.get("reconstructed_modalities"),
        revalidation_results=revalidation_results,
        domain_pack=pack,
    )

    return {
        "decision": decision,
        "abstain_reason": abstain_reason,
        "support_tier": support_tier,
        "uncertainty_score": round(scene_uncertainty, 4),
        "uncertainty_decomposition": uncertainty_decomposition,
        "scene_state": scene_state,
        "sensor_status": sensor_status,
        "descriptors": descriptors,
        "reconstruction": reconstruction,
        "revalidation": {
            "has_revalidation": len(revalidation_results) > 0,
            "sensors": revalidation_results,
        },
        "latency_ms": latency_ms,
        "has_evidence": has_evidence,
        "_latent_preds": recon_latents_np or {},
    }


class InferenceService:
    """
    Executes single-sample multimodal inference with optional failure masks,
    seeded corruptions, missing-sensor reconstruction, temporal history & revalidation,
    baseline counterfactual comparison, and DB persistence.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        replay_service: ReplayService,
        sensor_health_service: SensorHealthService,
        run_store: Optional[RunStore] = None,
        temporal_context: Optional[TemporalContextStore] = None,
        domain_registry: Optional[DomainPackRegistry] = None,
        modality_registry: Optional[ModalityHandlerRegistry] = None,
    ):
        self.model_manager = model_manager
        self.replay = replay_service
        self.sensor_health = sensor_health_service
        self.run_store = run_store
        self.temporal_context = temporal_context or TemporalContextStore()
        self.domain_registry = domain_registry or get_default_domain_registry()
        self.modality_registry = modality_registry or get_default_modality_registry()
        self._recent_analysis: BoundedLRU[str, Dict[str, Any]] = BoundedLRU(max_size=64)

    def _pack_for_domain(self, domain_id: Optional[str] = None) -> DomainPack:
        if domain_id and self.domain_registry.has(domain_id):
            return self.domain_registry.get(domain_id)
        bundle = self.model_manager.get_active_bundle()
        if bundle is not None:
            return bundle.domain_pack
        return self.replay.get_domain_pack()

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

        pack = bundle.domain_pack
        entry = self.replay.get_sample_entry(sample_id)
        forced_unavail, requested_availability = self.sensor_health.normalize_forced_unavailable(
            availability_mask=availability_mask,
            failure_mask=failure_mask,
            domain_pack=pack,
        )

        tensors, health_info, applied_corr = self.sensor_health.assess_sample(
            sample_id=entry["sample_id"],
            health_cfg=bundle.health_thresholds,
            forced_unavailable=forced_unavail,
            corruption_spec=corruption_preset,
            session_key=session_key,
            seed=seed,
            update_prev=True,
            domain_pack=pack,
        )

        history_snapshots, pending_recs, cal_residuals = self.temporal_context.get_context(
            session_key=session_key,
            drive_id=entry["drive_id"],
        )
        pending_lats = self.temporal_context.get_pending_latents(
            session_key=session_key,
            drive_id=entry["drive_id"],
        )

        primary = execute_model_pass(
            bundle,
            tensors,
            health_info,
            history_snapshots=history_snapshots,
            calibration_residuals=cal_residuals,
            pending_reconstructions=pending_recs,
            pending_latents=pending_lats,
            timestamp=float(entry.get("anchor_timestamp", 0.0)),
            modality_registry=self.modality_registry,
        )

        # Update temporal memory & consume any triggered revalidations
        rev_sensors = list((primary.get("revalidation") or {}).get("sensors", {}).keys())
        if rev_sensors:
            self.temporal_context.consume_revalidations(
                session_key=session_key,
                drive_id=entry["drive_id"],
                sensor_ids=rev_sensors,
                revalidation_results=primary["revalidation"]["sensors"],
            )
        self.temporal_context.record_observation(
            session_key=session_key,
            drive_id=entry["drive_id"],
            sample_id=entry["sample_id"],
            timestamp=float(entry.get("anchor_timestamp", 0.0)),
            descriptors=primary["descriptors"],
            reconstructed_modalities=primary["reconstruction"].get("reconstructed_modalities", {}),
            predicted_latents=primary.get("_latent_preds"),
        )

        situation_summary = build_situation_summary(
            decision=primary["decision"],
            abstain_reason=primary["abstain_reason"],
            support_tier=primary["support_tier"],
            uncertainty_score=primary["uncertainty_score"],
            sensor_status=primary["sensor_status"],
            scene_state=primary["scene_state"],
            reconstruction=primary["reconstruction"],
            revalidation=primary["revalidation"],
            uncertainty_decomposition=primary["uncertainty_decomposition"],
            timestamp=float(entry.get("anchor_timestamp", 0.0)),
            domain_pack=pack,
        )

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
                domain_pack=pack,
            )
            base_out = execute_model_pass(
                bundle,
                base_tensors,
                base_health,
                history_snapshots=None,
                calibration_residuals=None,
                pending_reconstructions=None,
                timestamp=float(entry.get("anchor_timestamp", 0.0)),
                modality_registry=self.modality_registry,
            )
            baseline_snapshot = {
                "decision": base_out["decision"],
                "abstain_reason": base_out["abstain_reason"],
                "support_tier": base_out["support_tier"],
                "uncertainty_score": base_out["uncertainty_score"],
                "uncertainty_decomposition": base_out["uncertainty_decomposition"],
                "latency_ms": base_out["latency_ms"],
                "scene_state": base_out["scene_state"],
                "sensor_status": base_out["sensor_status"],
                "descriptors": base_out["descriptors"],
            }

        run_id = f"run_{uuid.uuid4().hex[:12]}"
        payload: Dict[str, Any] = {
            "run_id": run_id,
            "domain_id": pack.domain_id,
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
            "descriptors": primary["descriptors"],
            "reconstruction": primary["reconstruction"],
            "revalidation": primary["revalidation"],
            "situation_summary": situation_summary,
            "baseline": baseline_snapshot,
            "ground_truth": entry.get("ground_truth", {}),
            "class_names": list(pack.class_names),
            "count_buckets": list(pack.output_buckets),
            "label_provenance": pack.narrative_templates.get(
                "label_provenance",
                "Domain-validated object/event reference (held-out replay verification)",
            ),
        }

        if persist and self.run_store is not None:
            self.run_store.save_inference_run(payload)

        self._recent_analysis.put(
            run_id,
            {
                "descriptors": primary["descriptors"],
                "reconstruction": primary["reconstruction"],
                "revalidation": primary["revalidation"],
                "situation_summary": situation_summary,
            },
        )
        return payload

    def _enrich_sensor_status(self, sensor_status: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        enriched: Dict[str, Dict[str, Any]] = {}
        for s, raw in (sensor_status or {}).items():
            entry = dict(raw)
            if "information_state" not in entry:
                st = str(entry.get("state", "UNKNOWN")).upper()
                if st == "HEALTHY" and entry.get("telemetry_status") == "OBSERVED":
                    entry["information_state"] = "OBSERVED"
                elif st in ("DEGRADED", "RECOVERING") and entry.get("available"):
                    entry["information_state"] = "INFERRED"
                else:
                    entry["information_state"] = "UNCERTAIN"
            enriched[s] = entry
        return enriched

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        if self.run_store is None:
            return None
        row = self.run_store.get_run(run_id)
        if row is not None:
            cached = self._recent_analysis.get(run_id) or {}
            row["sensor_status"] = self._enrich_sensor_status(row.get("sensor_status") or {})
            for key in ("descriptors", "reconstruction", "revalidation", "situation_summary"):
                if key in cached:
                    row[key] = cached[key]
            if "situation_summary" not in row:
                row_pack = self._pack_for_domain(row.get("domain_id"))
                row["situation_summary"] = build_situation_summary(
                    decision=row["decision"],
                    abstain_reason=row.get("abstain_reason"),
                    support_tier=row["support_tier"],
                    uncertainty_score=row["uncertainty_score"],
                    sensor_status=row["sensor_status"],
                    scene_state=row["scene_state"],
                    timestamp=float(row.get("timestamp", 0.0)),
                    domain_pack=row_pack,
                    domain_id=row.get("domain_id"),
                )
        return row

    def get_provenance(self, run_id: str) -> Optional[Dict[str, Any]]:
        if self.run_store is None:
            return None
        prov = self.run_store.get_provenance(run_id)
        if prov is not None:
            cached = self._recent_analysis.get(run_id) or {}
            prov["sensor_status"] = self._enrich_sensor_status(prov.get("sensor_status") or {})
            for key in ("reconstruction", "revalidation", "situation_summary"):
                if key in cached:
                    prov[key] = cached[key]
            if "situation_summary" not in prov:
                scene_map = {
                    f["field"]: {
                        "count_bucket": f["value"],
                        "presence_prob": f.get("presence_prob"),
                        "status": f["status"],
                        "information_state": f.get("information_state")
                        or ("UNCERTAIN" if f["status"] == "ABSTAINED" else "INFERRED"),
                    }
                    for f in (prov.get("fields") or [])
                }
                prov_pack = self._pack_for_domain(prov.get("domain_id"))
                prov["situation_summary"] = build_situation_summary(
                    decision=prov["decision"],
                    abstain_reason=prov.get("abstain_reason"),
                    support_tier=prov["support_tier"],
                    uncertainty_score=prov["uncertainty_score"],
                    sensor_status=prov["sensor_status"],
                    scene_state=scene_map,
                    timestamp=float(prov.get("timestamp", 0.0)),
                    domain_pack=prov_pack,
                    domain_id=prov.get("domain_id"),
                )
        return prov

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

        active_pack = active_bundle.domain_pack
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
            domain_pack=active_pack,
        )
        tensors, health_info, applied_corr = self.sensor_health.assess_sample(
            sample_id=entry["sample_id"],
            health_cfg=active_bundle.health_thresholds,
            forced_unavailable=forced_unavail,
            corruption_spec=corruption_preset,
            session_key=session_key,
            seed=seed,
            update_prev=False,
            domain_pack=active_pack,
        )

        target_artifact = artifact_name or active_bundle.resolved.artifact_name
        challenger = self.model_manager.load_challenger_bundle(target_artifact, challenger_ref)
        try:
            active_out = execute_model_pass(
                active_bundle,
                tensors,
                health_info,
                modality_registry=self.modality_registry,
            )
            ch_pack = challenger.domain_pack
            ch_tensors, ch_health, _ = self.sensor_health.assess_sample(
                sample_id=entry["sample_id"],
                health_cfg=challenger.health_thresholds,
                forced_unavailable=forced_unavail,
                corruption_spec=corruption_preset,
                session_key=session_key,
                seed=seed,
                update_prev=False,
                domain_pack=ch_pack,
            )
            challenger_out = execute_model_pass(
                challenger,
                ch_tensors,
                ch_health,
                modality_registry=self.modality_registry,
            )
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
            for s in active_pack.sensor_order
            if s in active_out["sensor_status"] and s in challenger_out["sensor_status"]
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
            for cname in active_pack.class_names
            if cname in active_out["scene_state"] and cname in challenger_out["scene_state"]
        }

        active_public = {k: v for k, v in active_out.items() if not str(k).startswith("_")}
        challenger_public = {k: v for k, v in challenger_out.items() if not str(k).startswith("_")}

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
                **active_public,
            },
            "challenger": {**ch_meta, **challenger_public},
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
