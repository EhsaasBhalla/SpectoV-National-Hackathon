"""Sensor recovery clip simulation and retrieval routes."""

from __future__ import annotations

from flask import Blueprint, jsonify

from app.extensions import get_container
from app.routes._request import parse_json_object

recovery_bp = Blueprint("recovery", __name__, url_prefix="/api/v1")


@recovery_bp.post("/recovery/simulate")
def simulate_recovery():
    c = get_container()
    body = parse_json_object(allow_empty=True)
    bundle = c.model_manager.get_active_bundle()
    pack = bundle.domain_pack if bundle is not None else c.replay_service.get_domain_pack()
    default_sensor = pack.sensor_order[0] if pack.sensor_order else "rgb"

    res = c.recovery_service.simulate(
        faulty_sensor=body.get("faulty_sensor") or default_sensor,
        fault_mode=body.get("fault_mode", "MISSING"),
        clip_drive_id=body.get("clip_drive_id") or None,
        outage_start=int(body.get("outage_start", 1)),
        outage_end=int(body.get("outage_end", 3)),
        max_steps=body.get("max_steps"),
        seed=int(body.get("seed", 42)),
        persist=True,
    )
    return jsonify(res)


@recovery_bp.get("/recovery/<sim_id>")
def get_recovery(sim_id: str):
    c = get_container()
    sim = c.recovery_service.get_simulation(sim_id)
    if sim is None:
        return jsonify({"error": "not_found", "detail": f"Recovery simulation '{sim_id}' was not found."}), 404
    return jsonify(sim)
