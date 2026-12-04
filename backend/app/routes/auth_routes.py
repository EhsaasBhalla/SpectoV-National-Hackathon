"""Authentication routes for registration, login, session verification, and logout."""

from __future__ import annotations

from flask import Blueprint, jsonify, make_response, request

from app.extensions import get_container
from app.routes._request import parse_json_object
from app.services.auth_service import AuthUnauthorizedError, AuthValidationError

auth_bp = Blueprint("auth", __name__, url_prefix="/api/v1/auth")
AUTH_COOKIE_NAME = "infera_auth_jwt"


def _extract_header_token() -> str:
    hdr = request.headers.get("X-Session-Token")
    if hdr and hdr.strip():
        return hdr.strip()
    auth_hdr = request.headers.get("Authorization", "")
    if auth_hdr.lower().startswith("bearer "):
        return auth_hdr[7:].strip()
    return ""


def _extract_cookie_token() -> str:
    return (request.cookies.get(AUTH_COOKIE_NAME) or "").strip()


def _extract_user_session_token() -> str:
    return _extract_header_token() or _extract_cookie_token()


def _attach_auth_cookie(resp, jwt_token: str, max_age_seconds: int) -> None:
    is_secure = bool(
        request.is_secure or request.headers.get("X-Forwarded-Proto", "").lower() == "https"
    )
    resp.set_cookie(
        AUTH_COOKIE_NAME,
        jwt_token,
        max_age=max(1, int(max_age_seconds)),
        httponly=True,
        samesite="Lax",
        secure=is_secure,
        path="/",
    )


def _clear_auth_cookie(resp) -> None:
    resp.delete_cookie(AUTH_COOKIE_NAME, path="/", samesite="Lax")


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
    prev_tokens = [tok for tok in (_extract_cookie_token(), _extract_header_token()) if tok]
    try:
        res = c.auth_service.register(
            full_name=body.get("full_name"),
            email=body.get("email"),
            password=body.get("password"),
            confirm_password=body.get("confirm_password"),
            organization=body.get("organization"),
            role=body.get("role", "operator"),
            previous_tokens=prev_tokens,
        )
    except AuthValidationError as exc:
        return jsonify({"error": "validation_error", "detail": str(exc), "fields": exc.fields}), 400
    resp = make_response(jsonify(res), 201)
    _attach_auth_cookie(resp, res["token"], c.auth_service.session_ttl_seconds)
    return resp


@auth_bp.post("/login")
def login_account():
    limited = _check_auth_rate_limit()
    if limited is not None:
        return limited

    c = get_container()
    body = parse_json_object(allow_empty=False)
    prev_tokens = [tok for tok in (_extract_cookie_token(), _extract_header_token()) if tok]
    try:
        res = c.auth_service.login(
            email=body.get("email"),
            password=body.get("password"),
            previous_tokens=prev_tokens,
        )
    except AuthValidationError as exc:
        return jsonify({"error": "validation_error", "detail": str(exc), "fields": exc.fields}), 400
    resp = make_response(jsonify(res), 200)
    _attach_auth_cookie(resp, res["token"], c.auth_service.session_ttl_seconds)
    return resp


@auth_bp.get("/me")
def get_current_user():
    c = get_container()
    header_tok = _extract_header_token()
    cookie_tok = _extract_cookie_token()
    token = header_tok or cookie_tok
    try:
        res = c.auth_service.verify_session(token)
    except AuthUnauthorizedError as exc:
        resp = make_response(jsonify({"error": "invalid_credentials", "detail": str(exc)}), 401)
        if cookie_tok and token == cookie_tok:
            _clear_auth_cookie(resp)
        return resp
    return jsonify(res), 200


@auth_bp.post("/logout")
def logout_account():
    c = get_container()
    header_tok = _extract_header_token()
    cookie_tok = _extract_cookie_token()
    revoked = False
    for tok in {t for t in (header_tok, cookie_tok) if t}:
        if c.auth_service.logout(tok):
            revoked = True
    resp = make_response(jsonify({"status": "logged_out", "revoked": revoked}), 200)
    _clear_auth_cookie(resp)
    return resp
