"""Sensor recovery clip simulation and retrieval routes."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from app.extensions import get_container

recovery_bp = Blueprint("recovery", __name__, url_prefix="/api/v1")


@recovery_bp.post("/recovery/simulate")
def simulate_recovery():
    c = get_container()
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify({"error": "invalid_request", "detail": "Request body must be a JSON object."}), 400

    res = c.recovery_service.simulate(
        faulty_sensor=body.get("faulty_sensor", "rgb"),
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
