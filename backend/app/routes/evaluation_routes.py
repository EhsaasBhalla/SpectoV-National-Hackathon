"""Held-out evaluation metrics, calibration, and slice breakdown routes."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from app.extensions import get_container
from app.routes._request import parse_json_object

evaluation_bp = Blueprint("evaluation", __name__, url_prefix="/api/v1")


@evaluation_bp.get("/evaluation")
def get_evaluation():
    c = get_container()
    return jsonify(c.evaluation_service.get_summary_bundle())


@evaluation_bp.post("/evaluation/policy-preview")
def preview_evaluation_policy():
    c = get_container()
    body = parse_json_object(allow_empty=False)
    if "threshold" not in body:
        return jsonify({"error": "invalid_request", "detail": "Field 'threshold' is required."}), 400
    return jsonify(c.evaluation_service.preview_risk_policy(float(body["threshold"])))
