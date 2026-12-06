"""Blueprint registration and centralized sanitized JSON error handling."""

from __future__ import annotations

import logging
from typing import Tuple, Type

from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException

from app.config import ConfigurationError, mask_database_url
from app.providers.base import ArtifactRefRejectedError, ArtifactResolutionError
from app.routes.auth_routes import auth_bp
from app.routes.dataset_routes import dataset_bp
from app.routes.evaluation_routes import evaluation_bp
from app.routes.explain_routes import explain_bp
from app.routes.health_routes import health_bp, root_probe_bp
from app.routes.inference_routes import inference_bp
from app.routes.model_routes import model_bp
from app.routes.recovery_routes import recovery_bp
from app.routes.report_routes import report_bp
from app.routes.sample_routes import sample_bp
from app.services.ai_explainer_service import InvalidExplainRequestError
from app.services.artifact_verifier import ArtifactVerificationError
from app.services.auth_service import AuthConflictError, AuthUnauthorizedError, AuthValidationError
from app.services.contract_validator import ContractValidationError
from app.services.inference_service import InvalidInferenceRequestError, ModelNotReadyError
from app.services.model_loader import ModelLoadError
from app.services.model_manager import RollbackUnavailableError
from app.services.recovery_service import InvalidRecoveryRequestError
from app.services.replay_service import ReplayAccessError, ReplayNotFoundError
from app.services.warmup_service import WarmupError

logger = logging.getLogger(__name__)

_ERROR_TABLE: Tuple[Tuple[Type[Exception], int, str], ...] = (
    (ReplayNotFoundError, 404, "not_found"),
    (ReplayAccessError, 400, "invalid_request"),
    (AuthValidationError, 400, "validation_error"),
    (AuthUnauthorizedError, 401, "invalid_credentials"),
    (AuthConflictError, 409, "account_exists"),
    (InvalidInferenceRequestError, 400, "invalid_request"),
    (InvalidRecoveryRequestError, 400, "invalid_request"),
    (InvalidExplainRequestError, 400, "invalid_request"),
    (ConfigurationError, 400, "configuration_error"),
    (ArtifactRefRejectedError, 400, "artifact_ref_rejected"),
    (ArtifactVerificationError, 422, "artifact_verification_failed"),
    (ContractValidationError, 422, "contract_validation_failed"),
    (WarmupError, 422, "model_warmup_failed"),
    (ModelLoadError, 422, "model_load_failed"),
    (ArtifactResolutionError, 502, "artifact_provider_error"),
    (RollbackUnavailableError, 409, "rollback_unavailable"),
    (ModelNotReadyError, 503, "model_not_ready"),
)


def register_blueprints(app: Flask) -> None:
    """Attach root health probes, all /api/v1 blueprints, and centralized exception handlers."""
    for bp in (
        root_probe_bp,
        health_bp,
        auth_bp,
        dataset_bp,
        sample_bp,
        inference_bp,
        recovery_bp,
        model_bp,
        evaluation_bp,
        explain_bp,
        report_bp,
    ):
        app.register_blueprint(bp)

    for exc_cls, status_code, error_code in _ERROR_TABLE:

        def _make_handler(code: int, name: str):
            def _handler(exc: Exception):
                return jsonify({"error": name, "detail": mask_database_url(str(exc))}), code

            return _handler

        app.register_error_handler(exc_cls, _make_handler(status_code, error_code))

    @app.errorhandler(ValueError)
    def _handle_value_error(exc: ValueError):
        return jsonify({"error": "invalid_request", "detail": mask_database_url(str(exc))}), 400

    @app.errorhandler(HTTPException)
    def _handle_http_exception(exc: HTTPException):
        return jsonify({"error": exc.name.lower().replace(" ", "_"), "detail": exc.description}), exc.code or 500

    @app.errorhandler(Exception)
    def _handle_unexpected(exc: Exception):
        logger.exception("Unhandled Flask exception: %s", mask_database_url(str(exc)))
        return jsonify({"error": "internal_server_error", "detail": "An unexpected server error occurred."}), 500
