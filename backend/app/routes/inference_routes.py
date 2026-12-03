"""Multimodal inference execution and persisted run/provenance retrieval routes."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from app.extensions import get_container
from app.routes._request import optional_dict_field, parse_json_object
from infera_core.enums import InferenceMode

inference_bp = Blueprint("inference", __name__, url_prefix="/api/v1")


@inference_bp.post("/inference/<sample_id>")
def run_sample_inference(sample_id: str):
    c = get_container()
    body = parse_json_object(allow_empty=True)

    availability_mask = optional_dict_field(body, "requested_availability_mask", "availability_mask")
    failure_mask = optional_dict_field(body, "failure_mask")
    corruption_preset = optional_dict_field(body, "corruption_preset")
    mode = body.get("mode", InferenceMode.ACCURACY_FIRST.value)
    compare_baseline = bool(body.get("compare_baseline", True))
    seed = int(body.get("seed", 42))
    session_key = request.headers.get("X-Session-Key", "default")

    result = c.inference_service.run_inference(
        sample_id=sample_id,
        availability_mask=availability_mask,
        failure_mask=failure_mask,
        corruption_preset=corruption_preset,
        mode=mode,
        compare_baseline=compare_baseline,
        session_key=session_key,
        seed=seed,
        persist=True,
    )
    return jsonify(result)


@inference_bp.get("/runs")
def list_runs():
    c = get_container()
    drive_id = request.args.get("drive_id") or None
    sample_id = request.args.get("sample_id") or None
    decision = request.args.get("decision") or None
    limit = request.args.get("limit", default=50, type=int)
    offset = request.args.get("offset", default=0, type=int)
    runs = c.inference_service.list_runs(
        drive_id=drive_id, sample_id=sample_id, decision=decision, limit=limit, offset=offset
    )
    return jsonify({"runs": runs, "count": len(runs)})


@inference_bp.get("/runs/<run_id>")
def get_run(run_id: str):
    c = get_container()
    run = c.inference_service.get_run(run_id)
    if run is None:
        return jsonify({"error": "not_found", "detail": f"Run '{run_id}' was not found."}), 404
    return jsonify(run)


@inference_bp.get("/provenance/<run_id>")
def get_provenance(run_id: str):
    c = get_container()
    prov = c.inference_service.get_provenance(run_id)
    if prov is None:
        return jsonify({"error": "not_found", "detail": f"Provenance for run '{run_id}' was not found."}), 404
    return jsonify(prov)
