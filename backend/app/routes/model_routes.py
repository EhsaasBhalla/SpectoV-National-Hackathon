"""Model catalog, active contract introspection, and protected admin model switching routes."""

from __future__ import annotations

from flask import Blueprint, g, jsonify, request

from app.extensions import get_container
from app.middleware.auth import require_admin_auth
from app.routes._request import parse_json_object

model_bp = Blueprint("models", __name__, url_prefix="/api/v1")


@model_bp.get("/models")
def list_models():
    c = get_container()
    return jsonify(c.model_manager.list_models())


@model_bp.get("/models/active")
def get_active_model():
    c = get_container()
    meta = c.model_manager.get_active_metadata()
    return jsonify(
        {
            "ready": c.model_manager.is_ready(),
            "model_source": c.model_manager.get_model_source(),
            "active_model": meta,
            "last_error": c.model_manager.get_last_error(),
        }
    )


@model_bp.get("/models/audit")
def list_model_audit():
    c = get_container()
    limit = request.args.get("limit", default=50, type=int)
    persisted = c.run_store.list_model_audit(limit=limit)
    events = persisted if persisted else list(reversed(c.model_manager.get_audit_log()))[:limit]
    return jsonify({"events": events, "count": len(events)})


@model_bp.post("/models/compare")
def compare_models():
    """Compare active champion vs. validated challenger side-by-side without mutating active state."""
    from app.routes._request import optional_dict_field

    c = get_container()
    body = parse_json_object(allow_empty=False)
    challenger_ref = str(body.get("challenger_ref") or body.get("reference") or "").strip()
    if not challenger_ref:
        return jsonify({"error": "invalid_request", "detail": "Field 'challenger_ref' is required."}), 400

    artifact_name = str(body.get("artifact_name") or "").strip() or None
    sample_id = str(body.get("sample_id") or "").strip() or None
    availability_mask = optional_dict_field(body, "requested_availability_mask", "availability_mask")
    failure_mask = optional_dict_field(body, "failure_mask")
    corruption_preset = optional_dict_field(body, "corruption_preset")
    seed = int(body.get("seed", 42))
    session_key = request.headers.get("X-Session-Key", "compare")

    comparison = c.inference_service.compare_models(
        challenger_ref=challenger_ref,
        artifact_name=artifact_name,
        sample_id=sample_id,
        availability_mask=availability_mask,
        failure_mask=failure_mask,
        corruption_preset=corruption_preset,
        session_key=session_key,
        seed=seed,
    )
    return jsonify(comparison)


@model_bp.post("/admin/models/activate")
@require_admin_auth
def activate_model():
    c = get_container()
    body = parse_json_object(allow_empty=False)

    artifact_name = str(body.get("artifact_name") or c.settings.wandb.artifact_name).strip()
    reference = str(body.get("reference") or "").strip()
    if not reference:
        return jsonify({"error": "invalid_request", "detail": "Field 'reference' is required."}), 400

    actor = getattr(g, "admin_actor", "admin")
    c.model_manager.activate(artifact_name, reference, actor=actor)
    return jsonify(
        {
            "status": "activated",
            "active_model": c.model_manager.get_active_metadata(),
            "model_source": c.model_manager.get_model_source(),
        }
    )


@model_bp.post("/admin/models/refresh")
@require_admin_auth
def refresh_model():
    c = get_container()
    actor = getattr(g, "admin_actor", "admin")
    c.model_manager.refresh(actor=actor)
    return jsonify(
        {
            "status": "refreshed",
            "active_model": c.model_manager.get_active_metadata(),
            "model_source": c.model_manager.get_model_source(),
        }
    )


@model_bp.post("/admin/models/rollback")
@require_admin_auth
def rollback_model():
    c = get_container()
    actor = getattr(g, "admin_actor", "admin")
    c.model_manager.rollback(actor=actor)
    return jsonify(
        {
            "status": "rolled_back",
            "active_model": c.model_manager.get_active_metadata(),
            "model_source": c.model_manager.get_model_source(),
        }
    )
