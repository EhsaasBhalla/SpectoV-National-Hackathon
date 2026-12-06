"""INFERA Flask application factory and dependency wiring."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from flask import Flask, request
from flask_cors import CORS

from app.config import AppSettings, load_settings
from app.db.engine import DatabaseEngineManager
from app.db.repository import RunStore
from app.extensions import ServiceContainer
from app.middleware.auth import AdminRateLimiter
from app.providers.base import ModelArtifactProvider
from app.providers.local_provider import LocalArtifactProvider
from app.providers.wandb_provider import WandbArtifactProvider
from app.routes import register_blueprints
from app.services.ai_explainer_service import AiExplainerService
from app.services.auth_service import AuthService
from app.services.evaluation_service import EvaluationService
from app.services.inference_service import InferenceService
from app.services.model_manager import ModelManager
from app.services.recovery_service import RecoveryService
from app.services.replay_service import ReplayService
from app.services.report_service import ProjectReportService
from app.services.sensor_health_service import SensorHealthService
from app.services.temporal_context import TemporalContextStore
from infera_core.domains.registry import get_default_domain_registry
from infera_core.modalities.handlers import get_default_modality_registry


def create_app(
    settings: Optional[AppSettings] = None,
    backend_root: Optional[Path] = None,
    auto_init_model: bool = True,
    primary_provider: Optional[ModelArtifactProvider] = None,
    fallback_provider: Optional[ModelArtifactProvider] = None,
) -> Flask:
    """Construct and wire the INFERA Flask API server cleanly without crashing on offline providers."""
    cfg = settings or load_settings(backend_root=backend_root, load_env_file=True)
    cfg.validate()

    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False

    CORS(
        app,
        resources={r"/api/*": {"origins": list(cfg.replay.cors_allowed_origins)}},
        supports_credentials=True,
        allow_headers=["Content-Type", "Authorization", "X-Admin-Token", "X-Actor", "X-Session-Key", "X-Session-Token"],
        methods=["GET", "POST", "OPTIONS"],
    )

    db_manager = DatabaseEngineManager(cfg.database, cfg.budget)
    db_mode = db_manager.initialize()
    run_store = RunStore(db_manager, retention_limit=cfg.budget.run_retention_limit)

    local_fallback = LocalArtifactProvider(
        root_dir=cfg.wandb.local_artifact_dir,
        expected_artifact_name=cfg.wandb.artifact_name,
        allowed_refs=cfg.wandb.allowed_refs,
        allow_latest=cfg.wandb.allow_latest,
        default_ref=cfg.wandb.model_ref,
    )
    if primary_provider is None:
        if cfg.wandb.enabled:
            primary_provider = WandbArtifactProvider(
                entity=cfg.wandb.entity,
                project=cfg.wandb.project,
                artifact_name=cfg.wandb.artifact_name,
                cache_root=cfg.wandb.local_cache_dir,
                allowed_refs=cfg.wandb.allowed_refs,
                allow_latest=cfg.wandb.allow_latest,
                api_key=cfg.wandb.api_key,
            )
            if fallback_provider is None and cfg.wandb.fallback_enabled:
                fallback_provider = local_fallback
        else:
            primary_provider = local_fallback
            if fallback_provider is None and cfg.wandb.fallback_enabled:
                fallback_provider = local_fallback

    domain_registry = get_default_domain_registry()
    modality_registry = get_default_modality_registry()

    model_manager = ModelManager(
        settings=cfg,
        primary_provider=primary_provider,
        fallback_provider=fallback_provider,
        run_store=run_store,
    )
    if auto_init_model:
        model_manager.initialize()

    if (
        cfg.wandb.enabled
        and cfg.wandb.sync_replay_bundle
        and not (cfg.replay.replay_bundle_dir / "replay_index.json").exists()
    ):
        sync_provider = (
            primary_provider
            if hasattr(primary_provider, "sync_replay_bundle")
            else WandbArtifactProvider(
                entity=cfg.wandb.entity,
                project=cfg.wandb.project,
                artifact_name=cfg.wandb.artifact_name,
                cache_root=cfg.wandb.local_cache_dir,
                allowed_refs=cfg.wandb.allowed_refs,
                allow_latest=cfg.wandb.allow_latest,
                api_key=cfg.wandb.api_key,
            )
        )
        try:
            sync_provider.sync_replay_bundle(
                replay_dir=cfg.replay.replay_bundle_dir,
                artifact_name=cfg.wandb.replay_artifact_name,
                reference=cfg.wandb.replay_ref,
            )
        except Exception as exc:
            app.logger.warning("Optional W&B replay bundle sync skipped: %s", exc)

    replay_service = ReplayService(
        replay_dir=cfg.replay.replay_bundle_dir,
        shard_lru_max=cfg.budget.replay_shard_lru_max,
        preview_lru_max=cfg.budget.preview_lru_max,
        domain_registry=domain_registry,
        modality_registry=modality_registry,
    )
    sensor_health_service = SensorHealthService(
        replay_service=replay_service,
        session_lru_max=cfg.budget.session_health_lru_max,
        domain_registry=domain_registry,
        modality_registry=modality_registry,
    )
    temporal_context = TemporalContextStore(
        session_lru_max=cfg.budget.session_health_lru_max,
        window_size=12,
    )
    inference_service = InferenceService(
        model_manager=model_manager,
        replay_service=replay_service,
        sensor_health_service=sensor_health_service,
        run_store=run_store,
        temporal_context=temporal_context,
        domain_registry=domain_registry,
        modality_registry=modality_registry,
    )
    recovery_service = RecoveryService(
        model_manager=model_manager,
        replay_service=replay_service,
        sensor_health_service=sensor_health_service,
        max_recovery_steps=cfg.budget.max_recovery_steps,
        run_store=run_store,
        domain_registry=domain_registry,
        modality_registry=modality_registry,
    )
    evaluation_service = EvaluationService(
        replay_dir=cfg.replay.replay_bundle_dir,
        model_manager=model_manager,
        domain_registry=domain_registry,
    )
    report_service = ProjectReportService(
        model_manager=model_manager,
        replay_service=replay_service,
        evaluation_service=evaluation_service,
        inference_service=inference_service,
        recovery_service=recovery_service,
        run_store=run_store,
        deploy_profile=cfg.budget.profile.value,
        db_mode=db_mode,
        domain_registry=domain_registry,
    )
    rate_limiter = AdminRateLimiter(max_per_minute=cfg.auth.rate_limit_per_min)
    auth_service = AuthService(
        db_manager=db_manager,
        secret_file_path=cfg.database.fallback_sqlite_path.parent / ".jwt_secret",
    )
    auth_service.ensure_demo_user()
    ai_explainer_service = AiExplainerService(
        llm_settings=cfg.llm,
        inference_service=inference_service,
        domain_registry=domain_registry,
    )

    app.extensions["infera"] = ServiceContainer(
        settings=cfg,
        db_manager=db_manager,
        run_store=run_store,
        model_manager=model_manager,
        replay_service=replay_service,
        sensor_health_service=sensor_health_service,
        temporal_context=temporal_context,
        inference_service=inference_service,
        recovery_service=recovery_service,
        evaluation_service=evaluation_service,
        report_service=report_service,
        rate_limiter=rate_limiter,
        auth_service=auth_service,
        ai_explainer_service=ai_explainer_service,
        domain_registry=domain_registry,
        modality_registry=modality_registry,
    )

    register_blueprints(app)

    @app.after_request
    def _security_headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        if (
            request.path.startswith("/api/v1/admin")
            or request.path.startswith("/api/v1/auth")
            or request.path == "/api/v1/health"
        ):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    return app
