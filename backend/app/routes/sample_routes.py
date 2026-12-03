"""Held-out drive listing, replay sample inspection, sensor status, and stream previews."""

from __future__ import annotations

from flask import Blueprint, Response, jsonify, request

from app.extensions import get_container
from infera_core.constants import SENSOR_ORDER, canonical_sensor_name
from infera_core.provenance import classify_telemetry_status, compute_support_tier

sample_bp = Blueprint("samples", __name__, url_prefix="/api/v1")

_FALLBACK_HEALTH_CFG = {
    "max_age_ms": {s: 150.0 for s in SENSOR_ORDER},
    "degraded_enter_quality": 0.45,
    "degraded_exit_quality": 0.60,
    "degraded_enter_windows_N": 3,
    "recovery_valid_samples_K": 4,
    "min_finite_fraction": 0.85,
    "min_point_count_ratio": 0.15,
    "min_image_std": 2.0,
    "min_laplacian_var": 8.0,
}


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
    return jsonify(c.replay_service.get_sample_detail(sample_id))


@sample_bp.get("/samples/<sample_id>/sensor-status")
def get_sample_sensor_status(sample_id: str):
    c = get_container()
    bundle = c.model_manager.get_active_bundle()
    health_cfg = bundle.health_thresholds if bundle is not None else _FALLBACK_HEALTH_CFG
    session_key = request.headers.get("X-Session-Key", "preview")

    _, health_info, _ = c.sensor_health_service.assess_sample(
        sample_id=sample_id,
        health_cfg=health_cfg,
        session_key=session_key,
        update_prev=False,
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
        for s in SENSOR_ORDER
    }
    entry = c.replay_service.get_sample_entry(sample_id)
    return jsonify(
        {
            "sample_id": entry["sample_id"],
            "drive_id": entry["drive_id"],
            "timestamp": float(entry.get("anchor_timestamp", 0.0)),
            "support_tier": compute_support_tier(health_info),
            "sensor_status": formatted,
        }
    )


@sample_bp.get("/samples/<sample_id>/preview/<modality>")
def get_sample_preview(sample_id: str, modality: str):
    c = get_container()
    mod_clean = str(modality or "").strip().lower()
    seed = request.args.get("seed", default=42, type=int)

    if mod_clean in ("imu", "gps", "aux"):
        target = canonical_sensor_name(mod_clean) if mod_clean in ("imu", "gps") else "imu"
        corr = _optional_corruption_from_query(target)
        return jsonify(c.replay_service.extract_aux_telemetry(sample_id, corruption_spec=corr, seed=seed))

    canon = canonical_sensor_name(mod_clean)
    corr = _optional_corruption_from_query(canon)
    if canon in ("rgb", "thermal"):
        png_bytes = c.replay_service.render_camera_png(sample_id, modality=canon, corruption_spec=corr, seed=seed)
        return Response(
            png_bytes,
            mimetype="image/png",
            headers={"Cache-Control": "public, max-age=60"},
        )

    max_points = request.args.get("max_points", default=2048, type=int)
    return jsonify(
        c.replay_service.extract_point_cloud_bev(
            sample_id=sample_id,
            modality=canon,
            max_points=max_points,
            corruption_spec=corr,
            seed=seed,
        )
    )
