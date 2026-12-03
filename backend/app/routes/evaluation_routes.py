"""Held-out evaluation metrics, calibration, and slice breakdown routes."""

from __future__ import annotations

from flask import Blueprint, jsonify

from app.extensions import get_container

evaluation_bp = Blueprint("evaluation", __name__, url_prefix="/api/v1")


@evaluation_bp.get("/evaluation")
def get_evaluation():
    c = get_container()
    return jsonify(c.evaluation_service.get_summary_bundle())
