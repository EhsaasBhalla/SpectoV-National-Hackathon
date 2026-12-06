"""Schema-validated plain-language AI incident explanation endpoint."""

from __future__ import annotations

from flask import Blueprint, jsonify

from app.extensions import get_container
from app.routes._request import parse_json_object

explain_bp = Blueprint("explain", __name__, url_prefix="/api/v1")


@explain_bp.post("/explain/ai")
def explain_incident_with_ai():
    """Generate a grounded, non-technical briefing from verified reconstruction & provenance outputs."""
    c = get_container()
    body = parse_json_object(allow_empty=False)
    run_id = body.get("run_id")
    inference_payload = body.get("inference")
    prefer_llm = bool(body.get("prefer_llm", True))

    result = c.ai_explainer_service.explain(
        run_id=str(run_id) if run_id else None,
        inference_payload=inference_payload if isinstance(inference_payload, dict) else None,
        prefer_llm=prefer_llm,
    )
    return jsonify(result)
