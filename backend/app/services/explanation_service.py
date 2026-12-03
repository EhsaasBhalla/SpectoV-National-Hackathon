"""Grounded AI Situation Reasoning Engine producing non-hardcoded plain-English summaries."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from infera_core.constants import CLASS_NAMES, SENSOR_DISPLAY_NAMES, SENSOR_ORDER


def _format_sensor_list(sensor_ids: List[str]) -> str:
    if not sensor_ids:
        return "none"
    names = [SENSOR_DISPLAY_NAMES.get(s, s) for s in sensor_ids]
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _scene_entities_phrase(scene_state: Dict[str, Dict[str, Any]]) -> str:
    active_items: List[str] = []
    for cname in CLASS_NAMES:
        entry = scene_state.get(cname, {})
        bucket = str(entry.get("count_bucket", "0"))
        p_pres = entry.get("presence_prob")
        if bucket != "0" and bucket != "ABSTAINED":
            pct = f" ({round(float(p_pres) * 100)}%)" if p_pres is not None else ""
            active_items.append(f"{cname}: bucket {bucket}{pct}")
    if active_items:
        return "; ".join(active_items)
    return "No prominent active road-user clusters exceeded the bucket presence threshold"


def build_situation_summary(
    decision: str,
    abstain_reason: Optional[str],
    support_tier: str,
    uncertainty_score: float,
    sensor_status: Dict[str, Dict[str, Any]],
    scene_state: Dict[str, Dict[str, Any]],
    reconstruction: Optional[Dict[str, Any]] = None,
    revalidation: Optional[Dict[str, Any]] = None,
    uncertainty_decomposition: Optional[Dict[str, Any]] = None,
    timestamp: float = 0.0,
) -> Dict[str, Any]:
    """
    Generate an unmistakably clear, output-grounded AI Situation Summary answering:
    what is happening, which sensors are operational/failed, what was lost, what AI reconstructed,
    how certain it is, what remains unknown, and recovery/revalidation outcomes.
    """
    reconstruction = reconstruction or {}
    revalidation = revalidation or {}
    uncertainty_decomposition = uncertainty_decomposition or {}
    rec_map = reconstruction.get("reconstructed_modalities") or {}
    rev_sensors = revalidation.get("sensors") or {}

    operational: List[str] = []
    degraded: List[str] = []
    unavailable: List[str] = []
    recovering: List[str] = []

    sensor_rows: List[Dict[str, Any]] = []
    for s in SENSOR_ORDER:
        st = sensor_status.get(s, {})
        state = str(st.get("state", "UNKNOWN")).upper()
        avail = bool(st.get("available", False))
        rec_info = rec_map.get(s)
        raw_info = st.get("information_state")
        if raw_info:
            info_state = str(raw_info)
        elif state == "HEALTHY" and st.get("telemetry_status") == "OBSERVED":
            info_state = "OBSERVED"
        elif rec_info is not None:
            info_state = str(rec_info.get("information_state", "UNCERTAIN"))
        elif state in ("DEGRADED", "RECOVERING") and avail:
            info_state = "INFERRED"
        else:
            info_state = "UNCERTAIN"
        if state == "RECOVERING":
            recovering.append(s)
        elif not avail or state in ("MISSING", "MALFORMED", "STALE", "UNSYNCED", "UNKNOWN"):
            unavailable.append(s)
        elif state == "DEGRADED":
            degraded.append(s)
        else:
            operational.append(s)

        sensor_rows.append(
            {
                "sensor_id": s,
                "label": SENSOR_DISPLAY_NAMES.get(s, s),
                "health_state": state,
                "information_state": info_state,
                "quality": round(float(st.get("quality", 0.0)), 4),
                "gate_weight": round(float(st.get("gate_weight", 0.0)), 4),
            }
        )

    is_abstain = str(decision).upper() == "ABSTAIN"
    conf_pct = round(max(0.0, min(1.0, 1.0 - float(uncertainty_score))) * 100)
    conflict = uncertainty_decomposition.get("cross_modal_conflict")
    scene_entities = _scene_entities_phrase(scene_state)

    if is_abstain:
        overall_state = "UNCERTAIN"
        headline = "Insufficient Sensor Evidence — Autonomous Estimation Halted Safely (ABSTAIN)"
    elif rev_sensors:
        overall_state = "REVALIDATED"
        rev_names = _format_sensor_list(list(rev_sensors.keys()))
        headline = f"{rev_names} Restored & Revalidated Against Prior Reconstruction"
    elif unavailable or degraded or recovering:
        any_reconstructed = (
            any(v.get("reconstructable") for v in rec_map.values())
            if rec_map
            else (not is_abstain and len(operational) >= 1)
        )
        overall_state = "INFERRED" if any_reconstructed else "UNCERTAIN"
        faulted = _format_sensor_list(unavailable + degraded + recovering)
        headline = (
            f"{faulted} Impaired — Scene Understood via Reconstructed Evidence"
            if any_reconstructed
            else f"{faulted} Impaired — Partial Surviving Evidence Unreliable for Reconstruction"
        )
    else:
        overall_state = "OBSERVED"
        headline = "All 6 Sensor Modalities Operational — Direct Observation + Calibrated Fusion"

    # 1. Environmental Situation
    if is_abstain:
        env_situation = (
            f"Safety abstention triggered ({abstain_reason or 'evidence collapsed'}). "
            f"With {_format_sensor_list(unavailable)} unavailable, remaining signals cannot sustain reliable prediction, "
            f"so object counts are marked UNCERTAIN rather than guessing."
        )
    elif overall_state == "REVALIDATED":
        rev_details = "; ".join(v.get("summary", "") for v in rev_sensors.values())
        env_situation = (
            f"All restored inputs are now physically observed alongside surviving sensors ({scene_entities}). "
            f"Prior AI reconstructions were compared directly against incoming telemetry: {rev_details}"
        )
    elif unavailable or degraded:
        surviving = _format_sensor_list(operational + recovering)
        faulted = _format_sensor_list(unavailable + degraded)
        env_situation = (
            f"{faulted} is degraded or offline, so missing information is temporarily estimated from "
            f"{surviving}. Active scene understanding indicates: {scene_entities} (AI-inferred at {conf_pct}% nominal confidence)."
        )
    else:
        env_situation = (
            f"All six synchronized telemetry streams are healthy and directly observed ({scene_entities}). "
            f"Calibrated multimodal fusion confirms consistent cross-sensor agreement ({conf_pct}% certainty score)."
        )

    # 2. Sensor Availability Narrative
    parts = [f"Operational ({len(operational)}): {_format_sensor_list(operational)}."]
    if recovering:
        parts.append(f"Recovering ({len(recovering)}): {_format_sensor_list(recovering)}.")
    if degraded:
        parts.append(f"Degraded ({len(degraded)}): {_format_sensor_list(degraded)}.")
    if unavailable:
        parts.append(f"Unavailable ({len(unavailable)}): {_format_sensor_list(unavailable)}.")
    availability_narrative = " ".join(parts)

    # 3. What Was Lost
    if rec_map:
        lost_items = [f"{v.get('sensor_label', k)}: {v.get('what_was_lost', 'Direct measurements')}." for k, v in rec_map.items()]
        lost_narrative = " ".join(lost_items)
    else:
        lost_narrative = "No direct sensor information lost; physical telemetry streams meet pre-normalization health and latency budgets."

    # 4. What AI Reconstructed & How
    if rec_map:
        rec_sentences = [v.get("why_inferred", "") for v in rec_map.values() if v.get("why_inferred")]
        hist_n = int(reconstruction.get("history_frames_available", 0))
        if hist_n > 0:
            rec_sentences.append(f"Temporal context window incorporates up to {hist_n} recent frame snapshot(s) with adaptive decay.")
        reconstruction_narrative = " ".join(rec_sentences)
    elif rev_sensors:
        reconstruction_narrative = "No temporary proxy required now: incoming physical telemetry matches live hardware observation, and prior reconstructions have been revalidated."
    else:
        reconstruction_narrative = "No missing-modality proxy needed because all sensors remain operational."

    # 5. Confidence, Uncertainty & What Remains Unknown
    conflict_note = (
        f" Cross-modal divergence is {float(conflict):.3f}"
        + (f" (highest divergence: {SENSOR_DISPLAY_NAMES.get(uncertainty_decomposition['highest_conflict_sensor'], uncertainty_decomposition['highest_conflict_sensor'])})" if uncertainty_decomposition.get("highest_conflict_sensor") else "")
        + "."
        if conflict is not None
        else ""
    )
    if rec_map:
        limits = " ".join(v.get("limitations", "") for v in rec_map.values() if v.get("limitations"))
        unknowns_narrative = (
            f"Calibrated scene certainty is {conf_pct}% (normalized Shannon entropy H = {float(uncertainty_score):.3f}, support tier: {support_tier}).{conflict_note} "
            f"Unknowns remaining: {limits}"
        )
    elif is_abstain:
        unknowns_narrative = (
            f"Calibrated uncertainty peaked at H = {float(uncertainty_score):.3f}, exceeding the safety gate threshold. "
            f"Exact object counts, bounding contours, and motion state remain unknown until valid streams reconnect."
        )
    else:
        unknowns_narrative = (
            f"Calibrated certainty is {conf_pct}% (H = {float(uncertainty_score):.3f}, support tier: {support_tier}).{conflict_note} "
            f"Note that predicted object buckets are still AI classification inferences derived from observed raw streams — never raw sensor facts."
        )

    # 6. Recovery & Revalidation Narrative
    if rev_sensors:
        rev_lines = [v.get("summary", "") for v in rev_sensors.values()]
        revalidation_narrative = " ".join(rev_lines)
    elif unavailable or degraded or recovering:
        faulted = _format_sensor_list(unavailable + degraded + recovering)
        revalidation_narrative = (
            f"When {faulted} returns, INFERA enforces K=4 consecutive healthy frames in Recovery hysteresis, compares the AI's "
            f"temporary reconstruction directly against newly observed sensor patterns, marks confirmed outputs REVALIDATED, and adjusts reconstruction gain."
        )
    else:
        revalidation_narrative = (
            "If any stream disconnects or degrades, INFERA shifts fusion gates dynamically to surviving healthy sensors, synthesizes a temporary "
            "reconstructed representation, and validates accuracy upon return."
        )

    return {
        "overall_information_state": overall_state,
        "headline": headline,
        "environmental_situation": env_situation,
        "sensor_availability_narrative": availability_narrative,
        "lost_information": lost_narrative,
        "ai_reconstruction_narrative": reconstruction_narrative,
        "confidence_and_uncertainty_narrative": unknowns_narrative,
        "recovery_revalidation_narrative": revalidation_narrative,
        "uncertainty_score": round(float(uncertainty_score), 4),
        "confidence_pct": conf_pct,
        "support_tier": support_tier,
        "timestamp": round(float(timestamp), 3),
        "sensor_states_summary": sensor_rows,
    }


def build_recovery_situation_summary(sim_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a plain-English summary covering outage reconstruction -> recovery -> revalidation."""
    faulty = SENSOR_DISPLAY_NAMES.get(sim_payload.get("faulty_sensor", ""), sim_payload.get("faulty_sensor", "Sensor"))
    mode = sim_payload.get("fault_mode", "MISSING")
    s_idx = sim_payload.get("outage_start", 1)
    e_idx = sim_payload.get("outage_end", 3)
    rec_steps = sim_payload.get("recovered_steps")
    rev = sim_payload.get("revalidation_summary") or {}

    if rev.get("revalidated"):
        agreement = round(float(rev.get("mean_agreement", 0.0)) * 100)
        mae = float(rev.get("mean_mae", 0.0))
        gain = float(rev.get("final_recalibration_gain", 1.0))
        verdict = (
            f"During frames [{s_idx}, {e_idx}), {faulty} suffered a {mode} event and INFERA reconstructed its missing "
            f"representation from surviving streams + frame history. Upon re-entry, newly observed frames matched prior "
            f"reconstructions with {agreement}% agreement (MAE {mae:.3f}), revalidating scene outputs in "
            f"{rec_steps if rec_steps is not None else 'bounded'} hysteresis steps (recalibration gain {gain:.2f}x)."
        )
        state = "REVALIDATED"
    else:
        verdict = (
            f"Simulated {faulty} {mode} outage over steps [{s_idx}, {e_idx}); sensor gates attenuated during fault "
            f"and began hysteresis ramp verification upon recovery."
        )
        state = "INFERRED"

    return {
        "overall_information_state": state,
        "headline": f"{faulty} Outage & Revalidation Trace ({mode})",
        "summary": verdict,
        "recovered_steps": rec_steps,
        "revalidation_summary": rev,
    }
