"""Model catalog, active contract introspection, and protected admin model switching routes."""

from __future__ import annotations

from flask import Blueprint, g, jsonify, request

from app.extensions import get_container
from app.middleware.auth import require_admin_auth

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


@model_bp.post("/admin/models/activate")
@require_admin_auth
def activate_model():
    c = get_container()
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "invalid_request", "detail": "Request body must be a JSON object."}), 400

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
