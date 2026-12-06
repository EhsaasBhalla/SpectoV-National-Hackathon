"""Grounded operational reasoning engine producing factual epistemic summaries across any DomainPack."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from infera_core.domains.pack import DomainPack
from infera_core.domains.registry import get_default_domain_registry


def _format_sensor_list(sensor_ids: List[str], display_names: Dict[str, str]) -> str:
    if not sensor_ids:
        return "none"
    names = [display_names.get(s, s) for s in sensor_ids]
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + f", and {names[-1]}"


def _scene_entities_phrase(scene_state: Dict[str, Dict[str, Any]], pack: DomainPack) -> str:
    zero_label = pack.output_buckets[0] if pack.output_buckets else "0"
    active_items: List[str] = []
    for cname in pack.class_names:
        entry = scene_state.get(cname, {})
        bucket = str(entry.get("count_bucket", zero_label))
        p_pres = entry.get("presence_prob")
        if bucket != zero_label and bucket != "ABSTAINED":
            pct = f" ({round(float(p_pres) * 100)}%)" if p_pres is not None else ""
            active_items.append(f"{cname}: bucket {bucket}{pct}")
    if active_items:
        return "; ".join(active_items)
    return pack.narrative_templates.get(
        "empty_entities_phrase",
        f"No prominent active {pack.terminology.get('entity_label', 'target clusters')} exceeded the bucket presence threshold",
    )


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
    *,
    domain_pack: Optional[DomainPack] = None,
    domain_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Generate an unmistakably clear, output-grounded AI Situation Summary answering:
    what is happening, which sensors are operational/failed, what was lost, what AI reconstructed,
    how certain it is, what remains unknown, and recovery/revalidation outcomes.
    """
    reg = get_default_domain_registry()
    pack = domain_pack or (reg.get(domain_id) if domain_id and reg.has(domain_id) else reg.get("cmht"))
    display_names = pack.sensor_display_names
    sensor_order = pack.sensor_order
    n_sensors = len(sensor_order)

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
    for s in sensor_order:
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
                "label": display_names.get(s, s),
                "health_state": state,
                "information_state": info_state,
                "quality": round(float(st.get("quality", 0.0)), 4),
                "gate_weight": round(float(st.get("gate_weight", 0.0)), 4),
            }
        )

    is_abstain = str(decision).upper() == "ABSTAIN"
    conf_pct = round(max(0.0, min(1.0, 1.0 - float(uncertainty_score))) * 100)
    conflict = uncertainty_decomposition.get("cross_modal_conflict")
    scene_entities = _scene_entities_phrase(scene_state, pack)

    if is_abstain:
        overall_state = "UNCERTAIN"
        headline = "Insufficient Sensor Evidence — Autonomous Estimation Halted Safely (ABSTAIN)"
    elif rev_sensors:
        overall_state = "REVALIDATED"
        rev_names = _format_sensor_list(list(rev_sensors.keys()), display_names)
        headline = f"{rev_names} Restored & Revalidated Against Prior Reconstruction"
    elif unavailable or degraded or recovering:
        any_reconstructed = (
            any(v.get("reconstructable") for v in rec_map.values())
            if rec_map
            else (not is_abstain and len(operational) >= 1)
        )
        overall_state = "INFERRED" if any_reconstructed else "UNCERTAIN"
        faulted = _format_sensor_list(unavailable + degraded + recovering, display_names)
        headline = (
            f"{faulted} Impaired — Scene Understood via Reconstructed Evidence"
            if any_reconstructed
            else f"{faulted} Impaired — Partial Surviving Evidence Unreliable for Reconstruction"
        )
    else:
        overall_state = "OBSERVED"
        headline = f"All {n_sensors} Sensor Modalities Operational — Direct Observation + Calibrated Fusion"

    if is_abstain:
        env_situation = (
            f"Safety abstention triggered ({abstain_reason or 'evidence collapsed'}). "
            f"With {_format_sensor_list(unavailable, display_names)} unavailable, remaining signals cannot sustain reliable prediction, "
            f"so outputs are marked UNCERTAIN rather than guessing."
        )
    elif overall_state == "REVALIDATED":
        rev_details = "; ".join(v.get("summary", "") for v in rev_sensors.values())
        env_situation = (
            f"All restored inputs are now physically observed alongside surviving sensors ({scene_entities}). "
            f"Prior cross-modal reconstructions were compared directly against incoming telemetry: {rev_details}"
        )
    elif unavailable or degraded:
        surviving = _format_sensor_list(operational + recovering, display_names)
        impaired_list = unavailable + degraded
        faulted = _format_sensor_list(impaired_list, display_names)
        verb = "are" if len(impaired_list) > 1 else "is"
        env_situation = (
            f"{faulted} {verb} degraded or offline, so missing information is temporarily estimated from "
            f"{surviving}. Active scene understanding indicates: {scene_entities} (inferred at {conf_pct}% nominal confidence)."
        )
    else:
        env_situation = (
            f"All {n_sensors} synchronized telemetry streams are healthy and directly observed ({scene_entities}). "
            f"Calibrated multimodal fusion confirms consistent cross-sensor agreement ({conf_pct}% certainty score)."
        )

    parts = [f"Operational ({len(operational)}): {_format_sensor_list(operational, display_names)}."]
    if recovering:
        parts.append(f"Recovering ({len(recovering)}): {_format_sensor_list(recovering, display_names)}.")
    if degraded:
        parts.append(f"Degraded ({len(degraded)}): {_format_sensor_list(degraded, display_names)}.")
    if unavailable:
        parts.append(f"Unavailable ({len(unavailable)}): {_format_sensor_list(unavailable, display_names)}.")
    availability_narrative = " ".join(parts)

    if rec_map:
        lost_items = [f"{v.get('sensor_label', k)}: {v.get('what_was_lost', 'Direct measurements')}." for k, v in rec_map.items()]
        lost_narrative = " ".join(lost_items)
    else:
        lost_narrative = "No direct sensor information lost; physical telemetry streams meet pre-normalization health and latency budgets."

    if rec_map:
        rec_sentences = [v.get("why_inferred", "") for v in rec_map.values() if v.get("why_inferred")]
        hist_n = int(reconstruction.get("history_frames_available", 0))
        if hist_n > 0:
            sample_lbl = pack.terminology.get("sample_label", "frame").lower()
            rec_sentences.append(f"Temporal context window incorporates up to {hist_n} recent {sample_lbl} snapshot(s) with adaptive decay.")
        reconstruction_narrative = " ".join(rec_sentences)
    elif rev_sensors:
        reconstruction_narrative = "No temporary proxy required now: incoming physical telemetry matches live hardware observation, and prior reconstructions have been revalidated."
    else:
        reconstruction_narrative = "No missing-modality proxy needed because all sensors remain operational."

    conflict_note = (
        f" Cross-modal divergence is {float(conflict):.3f}"
        + (f" (highest divergence: {display_names.get(uncertainty_decomposition['highest_conflict_sensor'], uncertainty_decomposition['highest_conflict_sensor'])})" if uncertainty_decomposition.get("highest_conflict_sensor") else "")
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
            f"Exact target states and spatial dynamics remain unknown until valid streams reconnect."
        )
    else:
        unknowns_narrative = (
            f"Calibrated certainty is {conf_pct}% (H = {float(uncertainty_score):.3f}, support tier: {support_tier}).{conflict_note} "
            f"Note that predicted buckets remain AI classification inferences derived from observed raw streams — never raw sensor facts."
        )

    if rev_sensors:
        rev_lines = [v.get("summary", "") for v in rev_sensors.values()]
        revalidation_narrative = " ".join(rev_lines)
    elif unavailable or degraded or recovering:
        faulted = _format_sensor_list(unavailable + degraded + recovering, display_names)
        revalidation_narrative = (
            f"When {faulted} returns, INFERA enforces Recovery hysteresis, compares its "
            f"temporary reconstruction directly against newly observed sensor patterns, marks confirmed outputs REVALIDATED, and adjusts reconstruction gain."
        )
    else:
        revalidation_narrative = (
            "If any stream disconnects or degrades, INFERA shifts fusion gates dynamically to surviving healthy sensors, synthesizes a temporary "
            "reconstructed representation, and validates accuracy upon return."
        )

    return {
        "domain_id": pack.domain_id,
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


def build_recovery_situation_summary(
    sim_payload: Dict[str, Any],
    *,
    domain_pack: Optional[DomainPack] = None,
) -> Dict[str, Any]:
    """Generate an operational summary covering outage reconstruction -> recovery -> revalidation."""
    reg = get_default_domain_registry()
    did = sim_payload.get("domain_id")
    pack = domain_pack or (reg.get(did) if did and reg.has(did) else reg.get("cmht"))
    faulty = pack.sensor_display_names.get(sim_payload.get("faulty_sensor", ""), sim_payload.get("faulty_sensor", "Sensor"))
    mode = sim_payload.get("fault_mode", "MISSING")
    s_idx = sim_payload.get("outage_start", 1)
    e_idx = sim_payload.get("outage_end", 3)
    rec_steps = sim_payload.get("recovered_steps")
    rev = sim_payload.get("revalidation_summary") or {}
    sample_lbl = pack.terminology.get("sample_label", "step").lower()

    if rev.get("revalidated"):
        agreement = round(float(rev.get("mean_agreement", 0.0)) * 100)
        mae = float(rev.get("mean_mae", 0.0))
        gain = float(rev.get("final_recalibration_gain", 1.0))
        verdict = (
            f"During {sample_lbl}s [{s_idx}, {e_idx}), {faulty} suffered a {mode} event and INFERA reconstructed its missing "
            f"representation from surviving streams + history. Upon re-entry, newly observed {sample_lbl}s matched prior "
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
