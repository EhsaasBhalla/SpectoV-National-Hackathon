"""Runtime sensor health engine, seeded corruption generator, and hysteresis recovery state machine."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

from infera_core.constants import SENSOR_ORDER
from infera_core.domains.pack import DomainPack
from infera_core.domains.registry import get_default_domain_registry
from infera_core.modalities.handlers import ModalityHandlerRegistry, get_default_modality_registry


def compute_sensor_health_and_quality(
    sample_tensors: Dict[str, Any],
    elig_row: Dict[str, Any],
    health_cfg: Dict[str, Any],
    forced_unavailable: Optional[Dict[str, bool]] = None,
    prev_tensors: Optional[Dict[str, Any]] = None,
    *,
    domain_pack: Optional[DomainPack] = None,
    modality_registry: Optional[ModalityHandlerRegistry] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate per-sensor availability, health state, quality q_m, and health feature vector
    strictly before dataset normalization via active DomainPack and ModalityHandlerRegistry.
    """
    pack = domain_pack or get_default_domain_registry().get("cmht")
    mreg = modality_registry or get_default_modality_registry()
    forced_unavailable = forced_unavailable or {}
    out: Dict[str, Dict[str, Any]] = {}
    max_ages = health_cfg["max_age_ms"]
    deg_enter_q = float(health_cfg.get("degraded_enter_quality", 0.45))
    min_finite = float(health_cfg.get("min_finite_fraction", 0.85))
    motion_context = pack.assess_context(sample_tensors)

    for spec in pack.modality_specs:
        s = spec.sensor_id
        sync_grade = str(elig_row.get(f"{s}_sync_grade", "MISSING")).upper()
        raw_delta = elig_row.get(f"{s}_delta_ms")
        delta_ms = float(raw_delta) if raw_delta is not None and np.isfinite(float(raw_delta)) else 1e6
        raw_elig = bool(elig_row.get(f"{s}_eligible", False))

        if forced_unavailable.get(s, False) or sync_grade == "MISSING":
            out[s] = {
                "state": "MISSING",
                "available": False,
                "synchrony_grade": "MISSING",
                "delta_ms": None,
                "quality": 0.0,
                "reason": "missing",
                "health_feats": np.zeros(4, np.float32),
            }
            continue
        if sync_grade == "UNSAFE" or not raw_elig:
            out[s] = {
                "state": "UNSYNCED",
                "available": False,
                "synchrony_grade": sync_grade,
                "delta_ms": delta_ms if delta_ms < 1e6 else None,
                "quality": 0.0,
                "reason": "unsynced",
                "health_feats": np.array([0.0, min(delta_ms / 200.0, 5.0), 0.0, 0.0], np.float32),
            }
            continue
        if delta_ms > float(max_ages.get(s, 500.0)):
            out[s] = {
                "state": "STALE",
                "available": False,
                "synchrony_grade": sync_grade,
                "delta_ms": delta_ms,
                "quality": 0.0,
                "reason": "stale",
                "health_feats": np.array([0.0, min(delta_ms / 200.0, 5.0), 0.0, 0.0], np.float32),
            }
            continue

        handler = mreg.get(spec.handler_type)
        quality, finite_frac, extra_stat, malformed_reason, degraded_reason = handler.assess_health(
            sample_tensors=sample_tensors,
            elig_row=elig_row,
            health_cfg=health_cfg,
            prev_tensors=prev_tensors,
            spec=spec,
        )

        if finite_frac < min_finite or malformed_reason is not None:
            state = "MALFORMED"
            avail = False
            quality = 0.0
            fault_reason = malformed_reason or "non_finite"
        elif quality < deg_enter_q:
            state = "DEGRADED"
            avail = True
            fault_reason = degraded_reason or "low_quality"
        else:
            state = "HEALTHY"
            avail = True
            fault_reason = "ok"

        is_freeze = bool(
            malformed_reason
            and (malformed_reason.startswith("frozen_") or malformed_reason in ("frozen_frame", "frozen_scan", "frozen_imu"))
        )
        cross_modal_contradiction = bool(is_freeze and motion_context == "ego_moving")
        hfeats = np.array([quality, min(delta_ms / 100.0, 5.0), finite_frac, extra_stat], dtype=np.float32)
        out[s] = {
            "state": state,
            "available": avail,
            "synchrony_grade": sync_grade,
            "delta_ms": delta_ms,
            "quality": round(quality, 4),
            "reason": fault_reason,
            "motion_context": motion_context,
            "cross_modal_contradiction": cross_modal_contradiction,
            "health_feats": hfeats,
        }
    return out


def apply_sensor_corruption(
    sample_tensors: Dict[str, Any],
    corruption_spec: Dict[str, Dict[str, Any]],
    seed: int = 42,
    *,
    domain_pack: Optional[DomainPack] = None,
    modality_registry: Optional[ModalityHandlerRegistry] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Apply deterministic, non-destructive corruptions via active DomainPack and ModalityHandlers."""
    pack = domain_pack or get_default_domain_registry().get("cmht")
    mreg = modality_registry or get_default_modality_registry()
    rng = np.random.default_rng(seed)
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sample_tensors.items()}
    meta: Dict[str, Any] = {}

    for raw_sensor, spec in corruption_spec.items():
        canon = pack.canonical_sensor_name(raw_sensor)
        ctype = str(spec.get("type", "none")).lower()
        sev = max(1, min(3, int(spec.get("severity", 1))))
        meta[canon] = {"type": ctype, "severity": sev}
        if ctype == "none":
            continue
        mod_spec = pack.get_modality(canon)
        mreg.get(mod_spec.handler_type).apply_corruption(out, ctype, sev, rng, mod_spec)
    return out, meta


class SensorRecoveryStateMachine:
    """Hysteresis state machine governing MISSING/DEGRADED -> RECOVERING -> HEALTHY across any sensor_order."""

    def __init__(self, health_cfg: Dict[str, Any], sensor_order: Sequence[str] = SENSOR_ORDER):
        self.cfg = health_cfg
        self.sensor_order = tuple(sensor_order)
        self.prev_state: Dict[str, str] = {s: "UNKNOWN" for s in self.sensor_order}
        self.good_streak: Dict[str, int] = {s: 0 for s in self.sensor_order}
        self.bad_streak: Dict[str, int] = {s: 0 for s in self.sensor_order}

    def step(self, instant_health: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        k_req = int(self.cfg["recovery_valid_samples_K"])
        n_deg = int(self.cfg["degraded_enter_windows_N"])
        exit_q = float(self.cfg["degraded_exit_quality"])
        out: Dict[str, Dict[str, Any]] = {}

        for s in self.sensor_order:
            h = dict(instant_health[s])
            raw_state = h["state"]
            q = float(h["quality"])
            prev = self.prev_state[s]

            if raw_state in ("MALFORMED", "FROZEN", "STALE", "MISSING", "UNSYNCED"):
                self.good_streak[s] = 0
                self.bad_streak[s] += 1
                final_state = raw_state
                avail = False
                eff_q = 0.0
            elif raw_state == "DEGRADED" or (prev == "DEGRADED" and q < exit_q):
                self.good_streak[s] = 0
                self.bad_streak[s] += 1
                final_state = "DEGRADED" if (self.bad_streak[s] >= n_deg or prev == "DEGRADED") else "HEALTHY"
                avail = True
                eff_q = q
            else:
                self.bad_streak[s] = 0
                if prev in ("MISSING", "STALE", "MALFORMED", "FROZEN", "UNSYNCED", "DEGRADED", "RECOVERING"):
                    self.good_streak[s] += 1
                    if self.good_streak[s] < k_req:
                        final_state = "RECOVERING"
                        ramp = float(self.good_streak[s]) / float(k_req)
                        eff_q = round(q * ramp, 4)
                        avail = True
                    else:
                        final_state = "HEALTHY"
                        eff_q = q
                        avail = True
                else:
                    final_state = "HEALTHY"
                    eff_q = q
                    avail = True

            self.prev_state[s] = final_state
            h["state"] = final_state
            h["available"] = avail
            h["quality"] = eff_q
            out[s] = h
        return out
