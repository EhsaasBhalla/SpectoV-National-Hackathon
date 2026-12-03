"""Provenance, support-tier, and epistemic boundary builders for INFERA outputs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from infera_core.constants import CLASS_NAMES, CORE3_SENSORS, COUNT_BUCKETS, SENSOR_ORDER


def compute_support_tier(sensor_health: Dict[str, Dict[str, Any]]) -> str:
    """Classify the active modality support tier without hiding degraded or async inputs."""
    avail_flags = {s: bool(sensor_health.get(s, {}).get("available", False)) for s in SENSOR_ORDER}
    if not any(avail_flags.values()):
        return "none"

    all_exact_six = all(
        avail_flags[s] and sensor_health[s].get("synchrony_grade") == "EXACT"
        for s in SENSOR_ORDER
    )
    if all_exact_six:
        return "exact_six"

    core_avail = sum(1 for s in CORE3_SENSORS if avail_flags[s])
    if core_avail == len(CORE3_SENSORS):
        return "full_core"
    if core_avail > 0:
        return "partial_core"
    return "auxiliary_only"


def classify_telemetry_status(health_entry: Dict[str, Any]) -> str:
    """Map runtime health state to strict telemetry boundary status."""
    state = str(health_entry.get("state", "UNKNOWN")).upper()
    avail = bool(health_entry.get("available", False))
    sync_grade = str(health_entry.get("synchrony_grade", "MISSING")).upper()

    if not avail or state in ("MISSING", "MALFORMED", "UNSYNCED", "UNKNOWN") or sync_grade == "UNSAFE":
        return "UNAVAILABLE"
    if state == "STALE":
        return "STALE"
    return "OBSERVED"


def uncertainty_band(score: float) -> str:
    """Map normalized Shannon entropy [0, 1] to qualitative calibration band."""
    if score < 0.35:
        return "LOW"
    if score < 0.70:
        return "MEDIUM"
    return "HIGH"


def build_inference_provenance(
    cal_probs: np.ndarray,
    scene_uncertainty: float,
    has_evidence: bool,
    alphas: np.ndarray,
    sensor_health: Dict[str, Dict[str, Any]],
    abstain_threshold: float,
    branch_disagreements: Optional[Dict[str, Optional[float]]] = None,
) -> Tuple[str, Optional[str], str, Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Construct strict OBSERVED vs. INFERRED vs. ABSTAINED output structures.

    Args:
        cal_probs: Calibrated (num_classes, num_buckets) float array.
        scene_uncertainty: Mean normalized entropy across classes in [0, 1].
        has_evidence: Whether any eligible available sensor contributed evidence.
        alphas: Fusion gate weights of shape (len(SENSOR_ORDER),).
        sensor_health: Per-sensor health dictionary from compute_sensor_health_and_quality.
        abstain_threshold: Uncertainty threshold above which the model abstains.

    Returns:
        Tuple of (decision, abstain_reason, support_tier, scene_state, sensor_status).
    """
    support_tier = compute_support_tier(sensor_health)
    if not has_evidence:
        decision = "ABSTAIN"
        abstain_reason: Optional[str] = "No eligible available sensor streams remaining."
    elif scene_uncertainty > float(abstain_threshold):
        decision = "ABSTAIN"
        abstain_reason = f"Calibrated scene uncertainty ({scene_uncertainty:.3f}) exceeded threshold ({abstain_threshold:.3f})."
    else:
        decision = "ESTIMATE"
        abstain_reason = None

    sensor_status: Dict[str, Dict[str, Any]] = {}
    contributing_sources: List[str] = []
    for idx, s in enumerate(SENSOR_ORDER):
        h = sensor_health[s]
        gate_w = round(float(alphas[idx]), 4)
        t_status = classify_telemetry_status(h)
        avail = bool(h.get("available", False))
        sensor_status[s] = {
            "state": str(h.get("state", "UNKNOWN")),
            "available": avail,
            "synchrony_grade": str(h.get("synchrony_grade", "MISSING")),
            "delta_ms": h.get("delta_ms"),
            "quality": round(float(h.get("quality", 0.0)), 4),
            "reason": str(h.get("reason", "unknown")),
            "cross_modal_contradiction": bool(h.get("cross_modal_contradiction", False)),
            "gate_weight": gate_w if has_evidence and avail else 0.0,
            "branch_disagreement": branch_disagreements.get(s) if branch_disagreements else None,
            "telemetry_status": t_status,
        }
        if avail and gate_w > 0.0:
            contributing_sources.append(s)

    band = uncertainty_band(scene_uncertainty)
    scene_state: Dict[str, Dict[str, Any]] = {}
    for ci, cname in enumerate(CLASS_NAMES):
        bprobs = cal_probs[ci]
        bucket_map = {b: round(float(bprobs[bi]), 4) for bi, b in enumerate(COUNT_BUCKETS)}
        presence_prob = round(float(1.0 - bprobs[0]), 4)
        pred_bucket = COUNT_BUCKETS[int(np.argmax(bprobs))]
        is_abstained = decision == "ABSTAIN"
        scene_state[cname] = {
            "count_bucket": "ABSTAINED" if is_abstained else pred_bucket,
            "presence_prob": None if is_abstained else presence_prob,
            "bucket_probs": bucket_map,
            "status": "ABSTAINED" if is_abstained else "INFERRED",
            "sources": contributing_sources if not is_abstained else [],
            "uncertainty": band if not is_abstained else "HIGH",
            "uncertainty_score": round(float(scene_uncertainty), 4),
        }

    return decision, abstain_reason, support_tier, scene_state, sensor_status
