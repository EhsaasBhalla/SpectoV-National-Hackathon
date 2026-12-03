"""Authentication routes for registration, login, session verification, and logout."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from app.extensions import get_container
from app.routes._request import parse_json_object
from app.services.auth_service import AuthValidationError

auth_bp = Blueprint("auth", __name__, url_prefix="/api/v1/auth")


def _extract_user_session_token() -> str:
    hdr = request.headers.get("X-Session-Token")
    if hdr and hdr.strip():
        return hdr.strip()
    auth_hdr = request.headers.get("Authorization", "")
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    return ""


def _check_auth_rate_limit():
    c = get_container()
    client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()
    allowed, retry_after = c.rate_limiter.allow(f"auth:{client_ip}")
    if not allowed:
        return (
            jsonify({"error": "rate_limit_exceeded", "detail": "Too many authentication attempts; retry shortly."}),
            429,
            {"Retry-After": str(retry_after)},
        )
    return None


@auth_bp.post("/register")
def register_account():
    limited = _check_auth_rate_limit()
    if limited is not None:
        return limited

    c = get_container()
    body = parse_json_object(allow_empty=False)
    try:
        res = c.auth_service.register(
            full_name=body.get("full_name"),
            email=body.get("email"),
            password=body.get("password"),
            confirm_password=body.get("confirm_password"),
            organization=body.get("organization"),
            role=body.get("role", "operator"),
        )
    except AuthValidationError as exc:
        return jsonify({"error": "validation_error", "detail": str(exc), "fields": exc.fields}), 400
    return jsonify(res), 201


@auth_bp.post("/login")
def login_account():
    limited = _check_auth_rate_limit()
    if limited is not None:
        return limited

    c = get_container()
    body = parse_json_object(allow_empty=False)
    try:
        res = c.auth_service.login(
            email=body.get("email"),
            password=body.get("password"),
        )
    except AuthValidationError as exc:
        return jsonify({"error": "validation_error", "detail": str(exc), "fields": exc.fields}), 400
    return jsonify(res), 200


@auth_bp.get("/me")
def get_current_user():
    c = get_container()
    token = _extract_user_session_token()
    res = c.auth_service.verify_session(token)
    return jsonify(res), 200


@auth_bp.post("/logout")
def logout_account():
    c = get_container()
    token = _extract_user_session_token()
    revoked = c.auth_service.logout(token)
    return jsonify({"status": "logged_out", "revoked": revoked}), 200
