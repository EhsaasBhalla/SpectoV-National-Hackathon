"""Contiguous recovery clip simulation service with hysteresis state machine and persistence."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional
import uuid

from app.db.repository import RunStore
from app.services.inference_service import ModelNotReadyError, execute_model_pass
from app.services.model_manager import ModelManager
from app.services.replay_service import ReplayNotFoundError, ReplayService
from app.services.sensor_health_service import SensorHealthService
from infera_core.constants import SENSOR_ORDER, canonical_sensor_name
from infera_core.health import SensorRecoveryStateMachine
from infera_core.provenance import classify_telemetry_status


class InvalidRecoveryRequestError(ValueError):
    """Raised when recovery simulation parameters are invalid."""


_DEFAULT_DEGRADATION: Dict[str, Dict[str, Any]] = {
    "rgb": {"type": "blur", "severity": 3},
    "thermal": {"type": "contrast_loss", "severity": 3},
    "lidar": {"type": "point_dropout", "severity": 3},
    "radar_cmht": {"type": "point_dropout", "severity": 3},
    "imu": {"type": "noise", "severity": 3},
    "gps": {"type": "jitter", "severity": 3},
}


class RecoveryService:
    """
    Replays a contiguous sequence of frames while injecting a bounded sensor fault window
    (``MISSING`` or ``DEGRADED``), tracking ``SensorRecoveryStateMachine`` transitions
    through ``RECOVERING`` back to ``HEALTHY``, and persisting results cleanly.
    """

    def __init__(
        self,
        model_manager: ModelManager,
        replay_service: ReplayService,
        sensor_health_service: SensorHealthService,
        max_recovery_steps: int = 30,
        run_store: Optional[RunStore] = None,
    ):
        self.model_manager = model_manager
        self.replay = replay_service
        self.sensor_health = sensor_health_service
        self.max_recovery_steps = max(3, int(max_recovery_steps))
        self.run_store = run_store

    def simulate(
        self,
        faulty_sensor: str = "rgb",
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

        canon_sensor = canonical_sensor_name(faulty_sensor)
        if canon_sensor not in SENSOR_ORDER:
            raise InvalidRecoveryRequestError(
                f"Unsupported faulty_sensor '{faulty_sensor}'; expected one of {SENSOR_ORDER}."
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
            # Allow user-selected bounded short DEGRADED clips (e.g. [2, 4)) to enter DEGRADED
            # cleanly during simulation while preserving standard N>=3 hysteresis for longer clips.
            sim_health_cfg["degraded_enter_windows_N"] = 1

        state_machine = SensorRecoveryStateMachine(sim_health_cfg)
        deg_enter_q = float(sim_health_cfg.get("degraded_enter_quality", 0.45))

        steps_out: List[Dict[str, Any]] = []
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
                    corr_spec = {canon_sensor: _DEFAULT_DEGRADATION[canon_sensor]}

            tensors, instant_health, _ = self.sensor_health.assess_sample(
                sample_id=sid,
                health_cfg=sim_health_cfg,
                forced_unavailable=forced_unavail,
                corruption_spec=corr_spec,
                session_key=f"recovery:{drive_id}",
                seed=seed + idx,
                update_prev=False,
            )

            # Ensure DEGRADED injection triggers below degraded_enter_quality whenever sensor was available
            if in_outage and mode_upper == "DEGRADED" and instant_health[canon_sensor]["available"]:
                if float(instant_health[canon_sensor]["quality"]) >= deg_enter_q:
                    clamped_q = round(deg_enter_q * 0.65, 4)
                    instant_health[canon_sensor]["quality"] = clamped_q
                    instant_health[canon_sensor]["state"] = "DEGRADED"
                    instant_health[canon_sensor]["reason"] = "injected_degradation"
                    instant_health[canon_sensor]["health_feats"][0] = clamped_q

            sm_health = state_machine.step(instant_health)
            exec_out = execute_model_pass(bundle, tensors, sm_health)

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

            step_sensors = {
                s: {
                    "state": sm_health[s]["state"],
                    "quality": sm_health[s]["quality"],
                    "available": sm_health[s]["available"],
                    "gate_weight": exec_out["sensor_status"][s]["gate_weight"],
                    "telemetry_status": classify_telemetry_status(sm_health[s]),
                }
                for s in SENSOR_ORDER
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
                    "decision": exec_out["decision"],
                    "support_tier": exec_out["support_tier"],
                    "uncertainty_score": exec_out["uncertainty_score"],
                    "latency_ms": exec_out["latency_ms"],
                    "scene_state": exec_out["scene_state"],
                    "sensor_states": step_sensors,
                }
            )

        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        sim_payload: Dict[str, Any] = {
            "sim_id": f"sim_{uuid.uuid4().hex[:12]}",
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
            "steps": steps_out,
        }

        if persist and self.run_store is not None:
            self.run_store.save_recovery_simulation(sim_payload)

        return sim_payload

    def get_simulation(self, sim_id: str) -> Optional[Dict[str, Any]]:
        if self.run_store is None:
            return None
        return self.run_store.get_recovery_simulation(sim_id)
