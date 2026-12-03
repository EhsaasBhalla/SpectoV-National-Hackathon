"""Shared Flask dependency container for INFERA services and database repositories."""

from __future__ import annotations

from dataclasses import dataclass

from flask import current_app

from app.config import AppSettings
from app.db.engine import DatabaseEngineManager
from app.db.repository import RunStore
from app.middleware.auth import AdminRateLimiter
from app.services.auth_service import AuthService
from app.services.evaluation_service import EvaluationService
from app.services.inference_service import InferenceService
from app.services.model_manager import ModelManager
from app.services.recovery_service import RecoveryService
from app.services.replay_service import ReplayService
from app.services.report_service import ProjectReportService
from app.services.sensor_health_service import SensorHealthService
from app.services.temporal_context import TemporalContextStore


@dataclass
class ServiceContainer:
    settings: AppSettings
    db_manager: DatabaseEngineManager
    run_store: RunStore
    model_manager: ModelManager
    replay_service: ReplayService
    sensor_health_service: SensorHealthService
    temporal_context: TemporalContextStore
    inference_service: InferenceService
    recovery_service: RecoveryService
    evaluation_service: EvaluationService
    report_service: ProjectReportService
    rate_limiter: AdminRateLimiter
    auth_service: AuthService


def get_container() -> ServiceContainer:
    """Return the bound ServiceContainer attached to the current Flask application."""
    return current_app.extensions["infera"]
