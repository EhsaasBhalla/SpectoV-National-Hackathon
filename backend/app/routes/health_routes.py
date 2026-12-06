"""Health & readiness endpoint exposing sanitized runtime, DB, W&B, and capability states."""

from __future__ import annotations

from flask import Blueprint, jsonify

from app.extensions import get_container
from infera_core.constants import CHALLENGE_LABEL, PROJECT_NAME, TAGLINE

health_bp = Blueprint("health", __name__, url_prefix="/api/v1")
root_probe_bp = Blueprint("root_probe", __name__)


@root_probe_bp.get("/")
@root_probe_bp.get("/healthz")
def root_health_probe():
    c = get_container()
    return jsonify(
        {
            "service": PROJECT_NAME,
            "status": "ok" if (c.model_manager.is_ready() and c.db_manager.health_check()["connected"]) else "degraded",
            "api_ready": True,
            "deploy_profile": c.settings.budget.profile.value,
        }
    )


@health_bp.get("/health")
def get_health():
    c = get_container()
    model_ready = c.model_manager.is_ready()
    replay_ok = c.replay_service.is_available()
    db_health = c.db_manager.health_check()

    status = "ok" if (model_ready and replay_ok and db_health["connected"]) else "degraded"
    return jsonify(
        {
            "status": status,
            "project": PROJECT_NAME,
            "challenge": CHALLENGE_LABEL,
            "tagline": TAGLINE,
            "api_ready": True,
            "model_ready": model_ready,
            "model_source": c.model_manager.get_model_source(),
            "replay_available": replay_ok,
            "deploy_profile": c.settings.budget.profile.value,
            "budget": c.settings.budget.to_public_dict(),
            "database": db_health,
            "wandb": c.settings.wandb.to_public_dict(),
            "ai_explainer": c.settings.llm.to_public_dict(),
            "auth": c.settings.auth.to_public_dict(),
            "permissions": {
                "auth_mode": c.settings.auth.mode,
                "can_activate_models": c.settings.auth.mode == "local_dev",
                "requires_admin_token": c.settings.auth.mode == "token",
            },
            "active_model": c.model_manager.get_active_metadata(),
            "last_error": c.model_manager.get_last_error(),
        }
    )
