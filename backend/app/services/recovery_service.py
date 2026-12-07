"""Contiguous recovery clip simulation service with hysteresis state machine, temporal reconstruction, revalidation, and recalibration."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
import uuid

from app.db.repository import RunStore
from app.services.explanation_service import build_recovery_situation_summary
from app.services.inference_service import ModelNotReadyError, execute_model_pass
from app.services.model_manager import ModelManager
from app.services.replay_service import ReplayNotFoundError, ReplayService
from app.services.sensor_health_service import SensorHealthService
from infera_core.domains.registry import DomainPackRegistry, get_default_domain_registry
from infera_core.health import SensorRecoveryStateMachine
from infera_core.modalities.handlers import ModalityHandlerRegistry, get_default_modality_registry
from infera_core.provenance import classify_telemetry_status


class InvalidRecoveryRequestError(ValueError):
    """Raised when recovery simulation parameters are invalid."""


class RecoveryService:
    """
    Replays a contiguous sequence of frames while injecting a bounded sensor fault window,
    tracks ``SensorRecoveryStateMachine`` transitions through ``RECOVERING -> HEALTHY``,
    reconstructs missing sensor representations during outages, compares them against newly
    observed telemetry upon return (``REVALIDATED``), and recalibrates reconstruction gain.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        replay_service: ReplayService,
        sensor_health_service: SensorHealthService,
        max_recovery_steps: int = 30,
        run_store: Optional[RunStore] = None,
        domain_registry: Optional[DomainPackRegistry] = None,
        modality_registry: Optional[ModalityHandlerRegistry] = None,
    ):
        self.model_manager = model_manager
        self.replay = replay_service
        self.sensor_health = sensor_health_service
        self.max_recovery_steps = max(3, int(max_recovery_steps))
        self.run_store = run_store
        self.domain_registry = domain_registry or get_default_domain_registry()
        self.modality_registry = modality_registry or get_default_modality_registry()

    def simulate(
        self,
        faulty_sensor: Optional[str] = None,
        fault_mode: str = "MISSING",
        clip_drive_id: Optional[str] = None,
        outage_start: int = 1,
        outage_end: int = 3,
        max_steps: Optional[int] = None,
        seed: int = 42,
        persist: bool = True,
    ) -> Dict[str, Any]:
        bundle = self.model_manager.get_active_bundle()
        if bundle is None:
            raise ModelNotReadyError(
                "No verified model bundle is currently active (model runtime is in degraded_unloaded standby)."
            )

        pack = bundle.domain_pack
        sensor_order = pack.sensor_order
        raw_sensor = faulty_sensor or (sensor_order[0] if sensor_order else "rgb")
        canon_sensor = pack.canonical_sensor_name(raw_sensor)
        if canon_sensor not in sensor_order:
            raise InvalidRecoveryRequestError(
                f"Unsupported faulty_sensor '{faulty_sensor}'; expected one of {list(sensor_order)}."
            )

        mode_upper = str(fault_mode or "MISSING").strip().upper()
        if mode_upper not in ("MISSING", "DEGRADED"):
            raise InvalidRecoveryRequestError(
                f"Unsupported fault_mode '{fault_mode}'; expected 'MISSING' or 'DEGRADED'."
            )

        step_cap = self.max_recovery_steps
        if max_steps is not None:
            step_cap = max(3, min(int(max_steps), self.max_recovery_steps))

        clip = self.replay.get_recovery_clip(drive_id=clip_drive_id, limit=step_cap)
        drive_id = clip["clip_drive_id"]
        samples = clip["samples"]
        if not samples:
            raise ReplayNotFoundError(f"Recovery clip '{drive_id}' contains no samples.")

        n_steps = len(samples)
        s_idx = max(0, min(int(outage_start), n_steps - 1))
        e_idx = max(s_idx + 1, min(int(outage_end), n_steps))

        sim_health_cfg = dict(bundle.health_thresholds)
        n_deg_cfg = int(sim_health_cfg.get("degraded_enter_windows_N", 3))
        if mode_upper == "DEGRADED" and (e_idx - s_idx) < n_deg_cfg:
            sim_health_cfg["degraded_enter_windows_N"] = 1

        state_machine = SensorRecoveryStateMachine(sim_health_cfg, sensor_order=sensor_order)
        deg_enter_q = float(sim_health_cfg.get("degraded_enter_quality", 0.45))
        default_deg_spec = pack.default_degradation.get(canon_sensor) or {"type": "noise", "severity": 3}

        steps_out: List[Dict[str, Any]] = []
        history_snapshots: List[Dict[str, Any]] = []
        pending_reconstructions: Dict[str, Dict[str, Any]] = {}
        pending_latents: Dict[str, Any] = {}
        cal_residuals: Dict[str, Dict[str, Any]] = {}
        reval_agreements: List[float] = []
        reval_maes: List[float] = []

        t_start = time.perf_counter()
        recovered_steps: Optional[int] = None
        entered_fault = False
        entered_recovery = False

        for idx, s_meta in enumerate(samples):
            sid = s_meta["sample_id"]
            in_outage = s_idx <= idx < e_idx

            corr_spec = None
            forced_unavail = None
            if in_outage:
                if mode_upper == "MISSING":
                    forced_unavail = {canon_sensor: True}
                else:
                    corr_spec = {canon_sensor: default_deg_spec}

            tensors, instant_health, _ = self.sensor_health.assess_sample(
                sample_id=sid,
                health_cfg=sim_health_cfg,
                forced_unavailable=forced_unavail,
                corruption_spec=corr_spec,
                session_key=f"recovery:{drive_id}",
                seed=seed + idx,
                update_prev=False,
                domain_pack=pack,
            )

            if in_outage and mode_upper == "DEGRADED" and instant_health[canon_sensor]["available"]:
                if float(instant_health[canon_sensor]["quality"]) >= deg_enter_q:
                    clamped_q = round(deg_enter_q * 0.65, 4)
                    instant_health[canon_sensor]["quality"] = clamped_q
                    instant_health[canon_sensor]["state"] = "DEGRADED"
                    instant_health[canon_sensor]["reason"] = "injected_degradation"
                    instant_health[canon_sensor]["health_feats"][0] = clamped_q

            sm_health = state_machine.step(instant_health)
            exec_out = execute_model_pass(
                bundle,
                tensors,
                sm_health,
                history_snapshots=history_snapshots[-12:],
                calibration_residuals=cal_residuals,
                pending_reconstructions=pending_reconstructions,
                pending_latents=pending_latents,
                timestamp=float(s_meta.get("timestamp", 0.0)),
                modality_registry=self.modality_registry,
            )

            step_rec = (exec_out.get("reconstruction") or {}).get("reconstructed_modalities", {}).get(canon_sensor)
            if in_outage and step_rec and step_rec.get("reconstructable"):
                pending_reconstructions[canon_sensor] = step_rec
                lat_pred = (exec_out.get("_latent_preds") or {}).get(canon_sensor)
                if lat_pred is not None:
                    pending_latents[canon_sensor] = lat_pred

            step_rev = (exec_out.get("revalidation") or {}).get("sensors", {}).get(canon_sensor)
            if step_rev is not None:
                reval_agreements.append(float(step_rev.get("pattern_agreement", 0.0)))
                reval_maes.append(float(step_rev.get("reconstruction_mae", 0.0)))
                cal_residuals[canon_sensor] = {
                    "ema_error": float(step_rev.get("reconstruction_mae", 0.0)),
                    "recalibration_gain": float(step_rev.get("recalibration_gain", 1.0)),
                    "validated_count": len(reval_maes),
                }
                if sm_health[canon_sensor]["state"] == "HEALTHY":
                    pending_reconstructions.pop(canon_sensor, None)
                    pending_latents.pop(canon_sensor, None)

            history_snapshots.append(
                {
                    "sample_id": sid,
                    "timestamp": float(s_meta.get("timestamp", 0.0)),
                    "descriptors": exec_out["descriptors"],
                }
            )

            faulty_sm = sm_health[canon_sensor]
            faulty_status = exec_out["sensor_status"][canon_sensor]
            cur_state = faulty_sm["state"]

            if cur_state in ("MISSING", "DEGRADED", "MALFORMED", "FROZEN", "STALE", "UNSYNCED"):
                entered_fault = True
            if idx >= e_idx:
                if cur_state == "RECOVERING":
                    entered_recovery = True
                elif cur_state == "HEALTHY" and recovered_steps is None and (entered_recovery or entered_fault):
                    recovered_steps = (idx - e_idx) + 1

            step_info_state = faulty_status.get("information_state") or (
                "REVALIDATED" if step_rev else ("INFERRED" if step_rec and step_rec.get("reconstructable") else ("UNCERTAIN" if in_outage else "OBSERVED"))
            )
            step_sensors = {
                s: {
                    "state": sm_health[s]["state"],
                    "quality": sm_health[s]["quality"],
                    "available": sm_health[s]["available"],
                    "gate_weight": exec_out["sensor_status"][s]["gate_weight"],
                    "telemetry_status": classify_telemetry_status(sm_health[s]),
                    "information_state": exec_out["sensor_status"][s].get("information_state", "OBSERVED"),
                }
                for s in sensor_order
            }
            steps_out.append(
                {
                    "step_index": idx,
                    "sample_id": sid,
                    "timestamp": float(s_meta.get("timestamp", 0.0)),
                    "in_outage": in_outage,
                    "faulty_sensor_state": cur_state,
                    "faulty_sensor_quality": faulty_sm["quality"],
                    "faulty_sensor_gate_weight": faulty_status["gate_weight"],
                    "information_state": step_info_state,
                    "reconstructed_estimate": step_rec.get("reconstructed_representation") if step_rec else None,
                    "revalidation": step_rev,
                    "decision": exec_out["decision"],
                    "support_tier": exec_out["support_tier"],
                    "uncertainty_score": exec_out["uncertainty_score"],
                    "latency_ms": exec_out["latency_ms"],
                    "scene_state": exec_out["scene_state"],
                    "sensor_states": step_sensors,
                }
            )

        reval_summary = {
            "revalidated": len(reval_agreements) > 0,
            "comparisons_count": len(reval_agreements),
            "mean_agreement": round(sum(reval_agreements) / len(reval_agreements), 4) if reval_agreements else None,
            "mean_mae": round(sum(reval_maes) / len(reval_maes), 4) if reval_maes else None,
            "final_recalibration_gain": cal_residuals.get(canon_sensor, {}).get("recalibration_gain", 1.0),
        }

        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        sim_payload: Dict[str, Any] = {
            "sim_id": f"sim_{uuid.uuid4().hex[:12]}",
            "domain_id": pack.domain_id,
            "clip_drive_id": drive_id,
            "faulty_sensor": canon_sensor,
            "fault_mode": mode_upper,
            "outage_start": s_idx,
            "outage_end": e_idx,
            "n_steps": n_steps,
            "recovered_steps": recovered_steps,
            "recovery_valid_samples_K": int(bundle.health_thresholds.get("recovery_valid_samples_K", 4)),
            "degraded_enter_windows_N": int(bundle.health_thresholds.get("degraded_enter_windows_N", 3)),
            "model_ref": bundle.model_ref,
            "total_latency_ms": total_latency_ms,
            "revalidation_summary": reval_summary,
            "steps": steps_out,
        }
        sim_payload["situation_summary"] = build_recovery_situation_summary(sim_payload, domain_pack=pack)

        if persist and self.run_store is not None:
            self.run_store.save_recovery_simulation(sim_payload)

        return sim_payload

    def _hydrate_simulation(self, sim: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if sim is None:
            return None
        steps = sim.get("steps") or []
        revals = [s.get("revalidation") for s in steps if isinstance(s.get("revalidation"), dict)]
        agreements = [float(r["pattern_agreement"]) for r in revals if r.get("pattern_agreement") is not None]
        maes = [float(r["reconstruction_mae"]) for r in revals if r.get("reconstruction_mae") is not None]
        gains = [float(r["applied_recalibration_gain"]) for r in revals if r.get("applied_recalibration_gain") is not None]
        sim.setdefault(
            "revalidation_summary",
            {
                "revalidated": len(revals) > 0,
                "comparisons_count": len(revals),
                "mean_agreement": round(sum(agreements) / len(agreements), 4) if agreements else None,
                "mean_mae": round(sum(maes) / len(maes), 4) if maes else None,
                "final_recalibration_gain": gains[-1] if gains else 1.0,
            },
        )
        if "situation_summary" not in sim:
            did = sim.get("domain_id")
            pack = self.domain_registry.get(did) if did and self.domain_registry.has(did) else None
            sim["situation_summary"] = build_recovery_situation_summary(sim, domain_pack=pack)
        return sim

    def get_simulation(self, sim_id: str) -> Optional[Dict[str, Any]]:
        if self.run_store is None:
            return None
        return self._hydrate_simulation(self.run_store.get_recovery_simulation(sim_id))

    def get_latest_simulation(self) -> Optional[Dict[str, Any]]:
        if self.run_store is None or not hasattr(self.run_store, "list_recovery_simulations"):
            return None
        rows = self.run_store.list_recovery_simulations(limit=1)
        return self._hydrate_simulation(rows[0]) if rows else None
