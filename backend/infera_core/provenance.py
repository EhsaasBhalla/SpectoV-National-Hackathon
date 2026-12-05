"""Provenance, support-tier, 4-state information taxonomy, and epistemic boundary builders for INFERA outputs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from infera_core.constants import CLASS_NAMES, CORE3_SENSORS, COUNT_BUCKETS, SENSOR_ORDER
from infera_core.domains.pack import DomainPack
from infera_core.domains.registry import get_default_domain_registry


def compute_support_tier(
    sensor_health: Dict[str, Dict[str, Any]],
    *,
    domain_pack: Optional[DomainPack] = None,
) -> str:
    """Classify active modality support tier across any configured DomainPack."""
    if domain_pack is not None:
        return domain_pack.classify_support_tier(sensor_health)
    return get_default_domain_registry().get("cmht").classify_support_tier(sensor_health)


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


def resolve_scene_information_state(
    decision: str,
    scene_uncertainty: float,
    revalidated_sensors: Optional[Dict[str, Any]] = None,
    abstain_threshold: float = 0.92,
) -> str:
    """Resolve mandatory 4-state epistemic status (OBSERVED/INFERRED/UNCERTAIN/REVALIDATED) for scene estimates."""
    if str(decision).upper() == "ABSTAIN" or float(scene_uncertainty) >= min(0.80, float(abstain_threshold)):
        return "UNCERTAIN"
    if revalidated_sensors:
        return "REVALIDATED"
    return "INFERRED"


def build_inference_provenance(
    cal_probs: np.ndarray,
    scene_uncertainty: float,
    has_evidence: bool,
    alphas: np.ndarray,
    sensor_health: Dict[str, Dict[str, Any]],
    abstain_threshold: float,
    branch_disagreements: Optional[Dict[str, Optional[float]]] = None,
    reconstructed_modalities: Optional[Dict[str, Dict[str, Any]]] = None,
    revalidation_results: Optional[Dict[str, Dict[str, Any]]] = None,
    *,
    domain_pack: Optional[DomainPack] = None,
) -> Tuple[str, Optional[str], str, Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """
    Construct strict OBSERVED / INFERRED / UNCERTAIN / REVALIDATED output structures
    using the active DomainPack's sensor_order, class_names, and output_buckets.
    """
    pack = domain_pack or get_default_domain_registry().get("cmht")
    sensor_order: Sequence[str] = pack.sensor_order or SENSOR_ORDER
    class_names: Sequence[str] = pack.class_names or CLASS_NAMES
    count_buckets: Sequence[str] = pack.output_buckets or COUNT_BUCKETS

    reconstructed_modalities = reconstructed_modalities or {}
    revalidation_results = revalidation_results or {}
    support_tier = compute_support_tier(sensor_health, domain_pack=pack)

    if not has_evidence:
        decision = "ABSTAIN"
        abstain_reason: Optional[str] = "No eligible available sensor streams remaining."
    elif scene_uncertainty > float(abstain_threshold):
        decision = "ABSTAIN"
        abstain_reason = (
            f"Calibrated scene uncertainty ({scene_uncertainty:.3f}) exceeded threshold ({abstain_threshold:.3f})."
        )
    else:
        decision = "ESTIMATE"
        abstain_reason = None

    sensor_status: Dict[str, Dict[str, Any]] = {}
    contributing_sources: List[str] = []
    for idx, s in enumerate(sensor_order):
        h = sensor_health[s]
        gate_w = round(float(alphas[idx]), 4)
        t_status = classify_telemetry_status(h)
        avail = bool(h.get("available", False))
        st_name = str(h.get("state", "UNKNOWN")).upper()
        rec_info = reconstructed_modalities.get(s)
        rev_info = revalidation_results.get(s)

        if rev_info is not None and avail:
            info_state = "REVALIDATED"
        elif t_status == "OBSERVED" and st_name == "HEALTHY":
            info_state = "OBSERVED"
        elif rec_info is not None:
            info_state = str(rec_info.get("information_state", "UNCERTAIN"))
        else:
            info_state = "UNCERTAIN"

        sensor_status[s] = {
            "state": st_name,
            "available": avail,
            "synchrony_grade": str(h.get("synchrony_grade", "MISSING")),
            "delta_ms": h.get("delta_ms"),
            "quality": round(float(h.get("quality", 0.0)), 4),
            "reason": str(h.get("reason", "unknown")),
            "cross_modal_contradiction": bool(h.get("cross_modal_contradiction", False)),
            "gate_weight": gate_w if has_evidence and avail else 0.0,
            "branch_disagreement": branch_disagreements.get(s) if branch_disagreements else None,
            "telemetry_status": t_status,
            "information_state": info_state,
            "reconstruction_confidence": rec_info.get("reconstruction_confidence") if rec_info else None,
            "what_was_lost": rec_info.get("what_was_lost") if rec_info else None,
            "revalidated": rev_info is not None,
        }
        if avail and gate_w > 0.0:
            contributing_sources.append(s)

    band = uncertainty_band(scene_uncertainty)
    scene_info_state = resolve_scene_information_state(
        decision=decision,
        scene_uncertainty=scene_uncertainty,
        revalidated_sensors=revalidation_results,
        abstain_threshold=abstain_threshold,
    )

    scene_state: Dict[str, Dict[str, Any]] = {}
    for ci, cname in enumerate(class_names):
        bprobs = cal_probs[ci]
        bucket_map = {b: round(float(bprobs[bi]), 4) for bi, b in enumerate(count_buckets)}
        presence_prob = round(float(1.0 - bprobs[0]), 4)
        pred_bucket = count_buckets[int(np.argmax(bprobs))]
        is_abstained = decision == "ABSTAIN"
        scene_state[cname] = {
            "count_bucket": "ABSTAINED" if is_abstained else pred_bucket,
            "presence_prob": None if is_abstained else presence_prob,
            "bucket_probs": bucket_map,
            "status": "ABSTAINED" if is_abstained else "INFERRED",
            "information_state": scene_info_state,
            "sources": contributing_sources if not is_abstained else [],
            "uncertainty": band if not is_abstained else "HIGH",
            "uncertainty_score": round(float(scene_uncertainty), 4),
        }

    return decision, abstain_reason, support_tier, scene_state, sensor_status
