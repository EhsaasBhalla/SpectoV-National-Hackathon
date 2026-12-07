"""Grounded AI plain-language incident explainer supporting Gemini JSON schema output and deterministic fallback."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from app.config import LlmSettings
from infera_core.domains.registry import DomainPackRegistry, get_default_domain_registry


class InvalidExplainRequestError(ValueError):
    """Raised when POST /api/v1/explain/ai receives malformed or empty telemetry input."""


_GEMINI_RESPONSE_SCHEMA: Dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "headline": {"type": "STRING"},
        "sensor_story": {"type": "STRING"},
        "reconstruction_explained": {"type": "STRING"},
        "safety_recommendation": {"type": "STRING"},
        "cited_metrics": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
        },
    },
    "required": [
        "headline",
        "sensor_story",
        "reconstruction_explained",
        "safety_recommendation",
        "cited_metrics",
    ],
}

_SYSTEM_PROMPT = """You are INFERA's plain-language safety briefing assistant explaining autonomous multi-sensor perception telemetry to a non-technical reviewer who does NOT know machine learning terms.

STRICT RULES (NON-NEGOTIABLE):
1. Use ONLY exact numbers, sensor names, states, and object detections present in the provided TELEMETRY_FACT_JSON.
2. NEVER invent objects, distances in exact meters (other than the provided bucket labels Near <15m, Mid 15-30m, Far >30m), weather assumptions not stated, or external causes.
3. Explicitly distinguish UNSYNCED dataset buses (where sync_grade is APPROXIMATE/UNSAFE/MISSING due to dataset alignment) from offline/MISSING or DEGRADED sensors.
4. Explain shared 2x2 spatial quadrant / range proxies simply as a coarse scene-wide estimate inferred from surviving sensors — NEVER claim GPS coordinates, IMU acceleration, or raw pixels were physically measured.
5. Avoid undefined ML jargon (explain terms naturally: say certainty % alongside H if cited, say sensor reliance share instead of alpha_m gate).
6. Output strictly valid JSON matching the required schema with concise, crystal-clear sentences."""


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return out if out == out else default
    except Exception:
        return default


def build_grounded_fact_snapshot(
    payload: Dict[str, Any],
    *,
    domain_registry: Optional[DomainPackRegistry] = None,
) -> Dict[str, Any]:
    """Extract a sanitized, strictly factual summary dictionary from inference/provenance JSON."""
    reg = domain_registry or get_default_domain_registry()
    domain_id = str(payload.get("domain_id") or "cmht")
    pack = reg.get(domain_id) if reg.has(domain_id) else reg.get("cmht")
    display_names = pack.sensor_display_names

    decision = str(payload.get("decision") or "UNKNOWN").upper()
    support_tier = str(payload.get("support_tier") or "unknown")
    abstain_reason = payload.get("abstain_reason")
    uncertainty = _safe_float(payload.get("uncertainty_score"), 1.0 if decision == "ABSTAIN" else 0.5)
    certainty_pct = round(max(0.0, min(1.0, 1.0 - uncertainty)) * 100)

    decomp = payload.get("uncertainty_decomposition") or {}
    conflict = decomp.get("cross_modal_conflict")
    highest_conflict_sid = decomp.get("highest_conflict_sensor")

    sensor_status = payload.get("sensor_status") or {}
    sensors_out: Dict[str, Dict[str, Any]] = {}
    healthy_labels: List[str] = []
    unsynced_labels: List[str] = []
    impaired_labels: List[str] = []

    for sid in pack.sensor_order:
        st = sensor_status.get(sid) or {}
        label = display_names.get(sid, sid)
        state = str(st.get("state") or "UNKNOWN").upper()
        info_state = str(st.get("information_state") or st.get("telemetry_status") or "UNKNOWN").upper()
        gate = round(_safe_float(st.get("gate_weight"), 0.0) * 100.0, 1)
        sync_grade = str(st.get("sync_grade") or "")
        eligible = bool(st.get("available", False))
        sensors_out[sid] = {
            "label": label,
            "state": state,
            "information_state": info_state,
            "available": eligible,
            "reliance_pct": gate,
            "sync_grade": sync_grade,
        }
        if state == "UNSYNCED":
            unsynced_labels.append(label)
        elif not eligible or state in ("MISSING", "MALFORMED", "STALE", "DEGRADED", "RECOVERING", "UNKNOWN"):
            impaired_labels.append(f"{label} ({state})")
        else:
            healthy_labels.append(f"{label} ({gate:.0f}% reliance)")

    scene_state = payload.get("scene_state") or {}
    # Support provenance `fields` array fallback if scene_state wasn't nested directly
    if not scene_state and isinstance(payload.get("fields"), list):
        scene_state = {
            row.get("field"): {
                "count_bucket": row.get("value"),
                "presence_prob": row.get("presence_prob"),
                "status": row.get("status"),
                "information_state": row.get("information_state"),
            }
            for row in payload["fields"]
            if row.get("field")
        }

    zero_bucket = pack.output_buckets[0] if pack.output_buckets else "0"
    active_detections: List[Dict[str, Any]] = []
    for cname in pack.class_names:
        row = scene_state.get(cname) or {}
        bucket = str(row.get("count_bucket") or zero_bucket)
        p_pres = row.get("presence_prob")
        if bucket != zero_bucket and bucket != "ABSTAINED":
            active_detections.append(
                {
                    "class": cname,
                    "count_bucket": bucket,
                    "presence_pct": round(_safe_float(p_pres) * 100) if p_pres is not None else None,
                    "provenance": row.get("information_state") or row.get("status") or "INFERRED",
                }
            )

    rec_map = (payload.get("reconstruction") or {}).get("reconstructed_modalities") or {}
    rec_items: List[Dict[str, Any]] = []
    for sid, rec in rec_map.items():
        if not isinstance(rec, dict):
            continue
        rep = rec.get("reconstructed_representation") or {}
        q_vals = rep.get("spatial_map_2x2") or []
        q_lbls = rep.get("quad_labels") or ["NW", "NE", "SW", "SE"]
        r_vals = rep.get("range_profile_3") or []
        r_lbls = rep.get("range_labels") or ["Near (<15m)", "Mid (15-30m)", "Far (>30m)"]
        contrib = rec.get("contributor_weights") or {}
        rec_items.append(
            {
                "sensor": rec.get("sensor_label") or display_names.get(sid, sid),
                "failure_state": rec.get("failure_state"),
                "information_state": rec.get("information_state"),
                "confidence_pct": round(_safe_float(rec.get("reconstruction_confidence")) * 100),
                "contributors": [
                    f"{display_names.get(k, k)} ({round(_safe_float(v) * 100)}%)"
                    for k, v in contrib.items()
                ],
                "spatial_quad_pct": {
                    q_lbls[i]: round(_safe_float(q_vals[i]) * 100) for i in range(min(len(q_lbls), len(q_vals)))
                },
                "range_profile_pct": {
                    r_lbls[i]: round(_safe_float(r_vals[i]) * 100) for i in range(min(len(r_lbls), len(r_vals)))
                },
                "limitation": rec.get("limitations"),
            }
        )

    rev_map = (payload.get("revalidation") or {}).get("sensors") or {}
    rev_items = [
        {
            "sensor": v.get("sensor_label") or display_names.get(k, k),
            "agreement_pct": round(_safe_float(v.get("pattern_agreement")) * 100),
            "mae": round(_safe_float(v.get("reconstruction_mae")), 3),
            "recalibration_gain": round(_safe_float(v.get("recalibration_gain"), 1.0), 2),
        }
        for k, v in rev_map.items()
        if isinstance(v, dict)
    ]

    dataset_unsync_note = None
    if unsynced_labels:
        approx_unsync = [
            display_names.get(sid, sid)
            for sid in pack.sensor_order
            if str((sensor_status.get(sid) or {}).get("state") or "").upper() == "UNSYNCED"
            and str((sensor_status.get(sid) or {}).get("sync_grade") or "").upper() in ("APPROXIMATE", "UNSAFE")
        ]
        if approx_unsync:
            dataset_unsync_note = (
                f"{', '.join(approx_unsync)} lacked strict sub-50ms hardware timestamp synchronization in this "
                f"sequence and were excluded cleanly by INFERA's timestamp gate (expected dataset property, not a software error)."
            )

    return {
        "domain_id": pack.domain_id,
        "domain_name": pack.display_name,
        "sample_id": payload.get("sample_id"),
        "drive_id": payload.get("drive_id"),
        "decision": decision,
        "abstain_reason": abstain_reason,
        "support_tier": support_tier,
        "certainty_pct": certainty_pct,
        "entropy_H": round(uncertainty, 4),
        "cross_modal_jsd_conflict": round(_safe_float(conflict), 4) if conflict is not None else None,
        "highest_conflict_sensor": display_names.get(highest_conflict_sid, highest_conflict_sid)
        if highest_conflict_sid
        else None,
        "healthy_sensors": healthy_labels,
        "unsynced_sensors": unsynced_labels,
        "impaired_sensors": impaired_labels,
        "dataset_unsync_note": dataset_unsync_note,
        "active_detections": active_detections,
        "reconstructed_streams": rec_items,
        "revalidated_streams": rev_items,
        "sensors": sensors_out,
    }


def _validate_structured_explanation(raw_obj: Any) -> Dict[str, Any]:
    if not isinstance(raw_obj, dict):
        raise ValueError("AI explanation response must be a JSON object.")
    required = (
        "headline",
        "sensor_story",
        "reconstruction_explained",
        "safety_recommendation",
        "cited_metrics",
    )
    cleaned: Dict[str, Any] = {}
    for key in required:
        val = raw_obj.get(key)
        if key == "cited_metrics":
            if not isinstance(val, list) or not any(str(x).strip() for x in val):
                raise ValueError("Missing non-empty 'cited_metrics' list.")
            cleaned[key] = [str(x).strip() for x in val if str(x).strip()][:8]
        else:
            s = str(val or "").strip()
            if not s:
                raise ValueError(f"Missing required text field '{key}'.")
            cleaned[key] = s
    return cleaned


def build_deterministic_explanation(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a strict, non-ML-jargon grounded briefing strictly from extracted telemetry facts."""
    decision = snapshot["decision"]
    certainty_pct = snapshot["certainty_pct"]
    h_val = snapshot["entropy_H"]
    healthy = snapshot["healthy_sensors"]
    unsynced = snapshot["unsynced_sensors"]
    impaired = snapshot["impaired_sensors"]
    dets = snapshot["active_detections"]
    recs = snapshot["reconstructed_streams"]
    revs = snapshot["revalidated_streams"]

    det_text = (
        ", ".join(
            f"{d['class']} (count {d['count_bucket']}"
            + (f", {d['presence_pct']}% confidence" if d["presence_pct"] is not None else "")
            + ")"
            for d in dets
        )
        if dets
        else "no active target objects above bucket threshold"
    )

    if decision == "ABSTAIN":
        headline = f"Safety Halt Triggered (ABSTAIN): insufficient reliable sensor input to make a trustworthy scene prediction."
    elif revs:
        r0 = revs[0]
        headline = f"{r0['sensor']} recovered and revalidated cleanly ({r0['agreement_pct']}% match); system indicates {det_text}."
    elif impaired or unsynced:
        headline = f"Continuity Maintained at {certainty_pct}% Certainty using healthy streams ({det_text})."
    else:
        headline = f"All sensors synchronized at {certainty_pct}% certainty; active detection indicates {det_text}."

    story_parts: List[str] = []
    if healthy:
        story_parts.append(f"Working sensors carrying the perception decision: {', '.join(healthy)}.")
    if impaired:
        story_parts.append(f"Hardware interruptions detected on: {', '.join(impaired)}.")
    if unsynced:
        story_parts.append(
            snapshot.get("dataset_unsync_note")
            or f"Timestamp-excluded streams ({', '.join(unsynced)}) remain isolated cleanly as UNSYNCED."
        )
    if not story_parts:
        story_parts.append("No eligible sensors remained available to inspect scene geometry.")

    if decision == "ABSTAIN":
        recon_text = (
            "With surviving sensors unable to constrain missing information, INFERA deliberately leaves temporary spatial "
            "proxies disabled (UNCERTAIN) instead of synthesizing an unverified guess."
        )
    elif revs:
        r0 = revs[0]
        recon_text = (
            f"Incoming {r0['sensor']} frames matched the system's temporary cross-modal prediction at {r0['agreement_pct']}% "
            f"spatial agreement (error MAE {r0['mae']}), locking recalibration gain at {r0['recalibration_gain']}x."
        )
    elif recs:
        usable = [r for r in recs if r.get("information_state") == "INFERRED"]
        sample_rec = usable[0] if usable else recs[0]
        top_quads = sorted(sample_rec["spatial_quad_pct"].items(), key=lambda kv: -kv[1])[:2]
        quad_str = ", ".join(f"{k} ({v}%)" for k, v in top_quads) if top_quads else "shared sectors"
        contrib_str = ", ".join(sample_rec["contributors"]) if sample_rec["contributors"] else "surviving streams"
        recon_text = (
            f"When {sample_rec['sensor']} is {sample_rec['failure_state']}, the shared 2x2 grid reflects scene-wide activity "
            f"inferred from {contrib_str} (highest activity in {quad_str}). Note: for non-camera streams like GPS/IMU, this "
            f"represents shared surrounding traffic context rather than raw physical coordinates or acceleration."
        )
    else:
        recon_text = "All active sensors are delivering physical telemetry directly; no temporary proxy substitution is required."

    if decision == "ABSTAIN":
        safety = (
            f"OPERATOR ACTION: STOP automated reliance immediately (Entropy H = {h_val:.4f}, Certainty {certainty_pct}%). "
            f"{snapshot.get('abstain_reason') or 'Evidence fell below the safety gate threshold.'}"
        )
    elif impaired:
        safety = (
            f"OPERATOR ACTION: Proceed with reconstructed situational awareness ({certainty_pct}% certainty, H = {h_val:.4f}), "
            f"while monitoring recovery of impaired feeds before clearing caution flags."
        )
    else:
        safety = (
            f"OPERATOR ACTION: Safe to rely on active output ({certainty_pct}% certainty, H = {h_val:.4f}, support tier: "
            f"{snapshot['support_tier']})."
        )

    cited = [f"Decision: {decision}", f"Certainty: {certainty_pct}% (H={h_val:.4f})"]
    if dets:
        d0 = dets[0]
        cited.append(
            f"{d0['class']}: bucket {d0['count_bucket']}"
            + (f" ({d0['presence_pct']}%)" if d0["presence_pct"] is not None else "")
        )
    if snapshot["cross_modal_jsd_conflict"] is not None:
        cited.append(f"Cross-sensor JSD: {snapshot['cross_modal_jsd_conflict']}")
    for r in recs[:2]:
        cited.append(f"{r['sensor']} ({r['failure_state']} -> {r['information_state']} {r['confidence_pct']}%)")

    return {
        "headline": headline,
        "sensor_story": " ".join(story_parts),
        "reconstruction_explained": recon_text,
        "safety_recommendation": safety,
        "cited_metrics": cited[:8],
    }


class AiExplainerService:
    """Produces schema-verified incident explanations via Gemini REST or deterministic fallback."""

    def __init__(
        self,
        llm_settings: Optional[LlmSettings] = None,
        inference_service=None,
        domain_registry: Optional[DomainPackRegistry] = None,
    ) -> None:
        self.llm = llm_settings or LlmSettings()
        self.inference_service = inference_service
        self.domain_registry = domain_registry or get_default_domain_registry()

    def _call_gemini(self, snapshot: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
        api_key = self.llm.gemini_api_key
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured on backend server.")

        primary_model = self.llm.gemini_model or "gemini-flash-lite-latest"
        candidate_models = [primary_model]
        for backup in ("gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"):
            if backup not in candidate_models:
                candidate_models.append(backup)

        prompt_text = (
            "TELEMETRY_FACT_JSON:\n"
            + json.dumps(snapshot, indent=2)
            + "\n\nProduce the operational incident briefing JSON now."
        )
        req_body = {
            "system_instruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": prompt_text}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 650,
                "responseMimeType": "application/json",
                "responseSchema": _GEMINI_RESPONSE_SCHEMA,
            },
        }
        payload_bytes = json.dumps(req_body).encode("utf-8")

        last_transient_exc: Optional[Exception] = None
        for idx, model in enumerate(candidate_models):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            req = urllib.request.Request(
                url,
                data=payload_bytes,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=18) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                candidates = raw.get("candidates") or []
                if not candidates:
                    raise ValueError("Gemini returned empty candidates list.")
                parts = ((candidates[0].get("content") or {}).get("parts")) or []
                if not parts or "text" not in parts[0]:
                    raise ValueError("Gemini candidate contained no text part.")
                parsed = json.loads(parts[0]["text"])
                return _validate_structured_explanation(parsed), model
            except urllib.error.HTTPError as exc:
                if exc.code in (404, 429, 500, 502, 503, 504) and idx < len(candidate_models) - 1:
                    last_transient_exc = exc
                    continue
                raise
            except (TimeoutError, urllib.error.URLError) as exc:
                if idx < len(candidate_models) - 1:
                    last_transient_exc = exc
                    continue
                raise

        if last_transient_exc is not None:
            raise last_transient_exc
        raise RuntimeError("No Gemini candidate models available.")

    def explain(
        self,
        *,
        run_id: Optional[str] = None,
        inference_payload: Optional[Dict[str, Any]] = None,
        prefer_llm: bool = True,
    ) -> Dict[str, Any]:
        source_payload: Optional[Dict[str, Any]] = None
        if isinstance(inference_payload, dict) and (
            inference_payload.get("decision") or inference_payload.get("sensor_status")
        ):
            source_payload = inference_payload
        elif run_id and self.inference_service is not None:
            prov = self.inference_service.get_provenance(str(run_id).strip())
            if prov is None:
                run_row = self.inference_service.get_run(str(run_id).strip())
                source_payload = run_row
            else:
                source_payload = prov

        if not source_payload:
            raise InvalidExplainRequestError(
                "Provide either a valid 'run_id' or an 'inference' telemetry object with decision/sensor_status."
            )

        snapshot = build_grounded_fact_snapshot(source_payload, domain_registry=self.domain_registry)
        fallback_reason: Optional[str] = None

        if prefer_llm and self.llm.gemini_api_key:
            try:
                explanation, model_used = self._call_gemini(snapshot)
                return {
                    "mode": "gemini_llm",
                    "model": model_used,
                    "llm_configured": True,
                    "fallback_reason": None,
                    "explanation": explanation,
                    "fact_snapshot": snapshot,
                }
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
                fallback_reason = re.sub(r"(?:AIza|AQ\.Ab)[0-9A-Za-z_-]+", "[REDACTED_KEY]", str(exc))

        explanation = build_deterministic_explanation(snapshot)
        return {
            "mode": "deterministic_fallback" if fallback_reason else "deterministic_grounded",
            "model": "grounded_template_v1",
            "llm_configured": bool(self.llm.gemini_api_key),
            "fallback_reason": fallback_reason,
            "explanation": explanation,
            "fact_snapshot": snapshot,
        }
