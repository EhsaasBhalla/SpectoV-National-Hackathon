"""Held-out drive listing, replay sample inspection, sensor status, and stream previews."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from app.extensions import get_container
from infera_core.provenance import classify_telemetry_status, compute_support_tier

sample_bp = Blueprint("samples", __name__, url_prefix="/api/v1")


def _active_domain_pack(c):
    bundle = c.model_manager.get_active_bundle()
    return bundle.domain_pack if bundle is not None else c.replay_service.get_domain_pack()


def _optional_corruption_from_query(canon_modality: str):
    ctype = (request.args.get("corruption_type") or "").strip().lower()
    if not ctype or ctype == "none":
        return None
    sev_raw = request.args.get("severity", "1")
    sev = max(1, min(3, int(sev_raw)))
    return {canon_modality: {"type": ctype, "severity": sev}}


@sample_bp.get("/drives")
def list_drives():
    c = get_container()
    return jsonify({"drives": c.replay_service.list_drives()})


@sample_bp.get("/samples")
def list_samples():
    c = get_container()
    drive_id = request.args.get("drive_id") or None
    split = request.args.get("split") or None
    limit = request.args.get("limit", default=100, type=int)
    offset = request.args.get("offset", default=0, type=int)
    return jsonify(c.replay_service.list_samples(drive_id=drive_id, split=split, limit=limit, offset=offset))


@sample_bp.get("/samples/<sample_id>")
def get_sample(sample_id: str):
    c = get_container()
    pack = _active_domain_pack(c)
    return jsonify(c.replay_service.get_sample_detail(sample_id, domain_pack=pack))


@sample_bp.get("/samples/<sample_id>/sensor-status")
def get_sample_sensor_status(sample_id: str):
    c = get_container()
    bundle = c.model_manager.get_active_bundle()
    pack = _active_domain_pack(c)
    health_cfg = bundle.health_thresholds if bundle is not None else pack.fallback_health_cfg
    session_key = request.headers.get("X-Session-Key", "preview")

    _, health_info, _ = c.sensor_health_service.assess_sample(
        sample_id=sample_id,
        health_cfg=health_cfg,
        session_key=session_key,
        update_prev=False,
        domain_pack=pack,
    )
    formatted = {
        s: {
            "state": health_info[s]["state"],
            "available": bool(health_info[s]["available"]),
            "synchrony_grade": health_info[s]["synchrony_grade"],
            "delta_ms": health_info[s]["delta_ms"],
            "quality": health_info[s]["quality"],
            "gate_weight": None,
            "reason": health_info[s]["reason"],
            "telemetry_status": classify_telemetry_status(health_info[s]),
        }
        for s in pack.sensor_order
    }
    entry = c.replay_service.get_sample_entry(sample_id)
    return jsonify(
        {
            "domain_id": pack.domain_id,
            "sample_id": entry["sample_id"],
            "drive_id": entry["drive_id"],
            "timestamp": float(entry.get("anchor_timestamp", 0.0)),
            "support_tier": compute_support_tier(health_info, domain_pack=pack),
            "sensor_status": formatted,
        }
    )


@sample_bp.get("/samples/<sample_id>/preview/<modality>")
def get_sample_preview(sample_id: str, modality: str):
    c = get_container()
    pack = _active_domain_pack(c)
    mod_clean = str(modality or "").strip().lower()
    seed = request.args.get("seed", default=42, type=int)
    max_points = request.args.get("max_points", default=2048, type=int)

    aux_cfg = pack.aux_preview_group
    if aux_cfg and mod_clean in tuple(aux_cfg.get("aliases", ())):
        corr_target = (
            pack.canonical_sensor_name(mod_clean)
            if mod_clean in pack.aliases
            else str(aux_cfg["primary"])
        )
    else:
        corr_target = pack.canonical_sensor_name(mod_clean)
    corr = _optional_corruption_from_query(corr_target)

    ctype, body = c.replay_service.render_preview(
        sample_id,
        modality=mod_clean,
        max_points=max_points,
        corruption_spec=corr,
        seed=seed,
        domain_pack=pack,
    )
    if ctype == "image/png":
        return Response(
            body,
            mimetype="image/png",
            headers={"Cache-Control": "public, max-age=60"},
        )
    return jsonify(body)
