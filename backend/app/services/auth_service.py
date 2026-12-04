"""User account validation, salted password hashing, and signed HS256 JWT DB session management."""

from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
from typing import Any, Dict, Iterable, Optional

from sqlalchemy import select
from sqlalchemy.orm import selectinload
from werkzeug.security import check_password_hash, generate_password_hash

from app.db.engine import DatabaseEngineManager
from app.db.mixins import utc_now
from app.db.models import UserAccountRecord, UserSessionRecord
from infera_core.enums import UserRole

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
DEMO_USER_EMAIL = "demo@infera.ai"
DEMO_USER_NAME = "Demo Operator"
DEMO_USER_SECRET = "InferaDemo1"


class AuthValidationError(ValueError):
    """Raised on invalid registration/login fields with field-level feedback."""

    def __init__(self, message: str, fields: Optional[Dict[str, str]] = None):
        super().__init__(message)
        self.fields = fields or {}


class AuthConflictError(RuntimeError):
    """Raised when registering an email already present in the database."""


class AuthUnauthorizedError(RuntimeError):
    """Raised on invalid login credentials or missing/expired session tokens."""


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    pad_len = (-len(segment)) % 4
    return base64.urlsafe_b64decode((segment + ("=" * pad_len)).encode("ascii"))


def _encode_hs256_jwt(payload: Dict[str, Any], secret: str) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def _decode_hs256_jwt(token: str, secret: str, *, verify_exp: bool = True, now_ts: Optional[float] = None) -> Dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3 or not all(parts):
        raise AuthUnauthorizedError("Malformed JWT session token.")

    h_b64, p_b64, s_b64 = parts
    try:
        header = json.loads(_b64url_decode(h_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
        supplied_sig = _b64url_decode(s_b64)
    except Exception as exc:
        raise AuthUnauthorizedError("Invalid JWT encoding.") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256" or header.get("typ") != "JWT":
        raise AuthUnauthorizedError("Unsupported JWT header.")
    if not isinstance(payload, dict) or not payload.get("jti") or not payload.get("sub"):
        raise AuthUnauthorizedError("JWT payload missing required session claims.")

    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    if not hmac.compare_digest(supplied_sig, expected_sig):
        raise AuthUnauthorizedError("Invalid JWT signature.")

    if verify_exp:
        exp_val = payload.get("exp")
        if not isinstance(exp_val, (int, float)):
            raise AuthUnauthorizedError("JWT session missing expiration claim.")
        ref_ts = float(now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp())
        if ref_ts >= float(exp_val):
            raise AuthUnauthorizedError("JWT session expired. Please sign in again.")

    return payload


def _resolve_jwt_secret(explicit_secret: Optional[str], secret_file_path: Optional[Path]) -> str:
    if explicit_secret and explicit_secret.strip():
        return explicit_secret.strip()
    env_secret = (os.getenv("JWT_SECRET_KEY") or os.getenv("INFERA_JWT_SECRET") or "").strip()
    if env_secret:
        return env_secret
    if secret_file_path is not None:
        try:
            secret_file_path.parent.mkdir(parents=True, exist_ok=True)
            if secret_file_path.exists():
                existing = secret_file_path.read_text(encoding="utf-8").strip()
                if len(existing) >= 32:
                    return existing
            generated = secrets.token_urlsafe(48)
            secret_file_path.write_text(generated, encoding="utf-8")
            return generated
        except OSError:
            pass
    return secrets.token_urlsafe(48)


def _validate_email(raw: Any) -> tuple[Optional[str], Optional[str]]:
    email = str(raw or "").strip().lower()
    if not email:
        return None, "Email address is required."
    if len(email) > 160:
        return None, "Email address must be 160 characters or fewer."
    if not EMAIL_RE.match(email):
        return None, "Enter a valid email address (e.g. name@domain.com)."
    return email, None


def _validate_full_name(raw: Any) -> tuple[Optional[str], Optional[str]]:
    name = " ".join(str(raw or "").split())
    if not name:
        return None, "Full name is required."
    if len(name) < 2 or len(name) > 80:
        return None, "Full name must be between 2 and 80 characters."
    if any(ord(ch) < 32 for ch in name):
        return None, "Full name contains invalid control characters."
    return name, None


def _validate_password_policy(raw: Any) -> Optional[str]:
    pw = str(raw or "")
    if not pw:
        return "Password is required."
    if len(pw) < 8 or len(pw) > 128:
        return "Password must be between 8 and 128 characters."
    if not any(ch.isupper() for ch in pw):
        return "Password must include at least one uppercase letter."
    if not any(ch.islower() for ch in pw):
        return "Password must include at least one lowercase letter."
    if not any(ch.isdigit() for ch in pw):
        return "Password must include at least one digit."
    return None


class AuthService:
    """
    Handles DB-backed operator registration, credential verification,
    salted password storage, signed HS256 JWTs, expiry, and single-location sessions.
    """

    def __init__(
        self,
        db_manager: DatabaseEngineManager,
        session_ttl_hours: float = 24,
        jwt_secret: Optional[str] = None,
        secret_file_path: Optional[Path] = None,
    ):
        self.db = db_manager
        self.session_ttl_seconds = max(1, int(round(float(session_ttl_hours) * 3600)))
        self.session_ttl_hours = float(session_ttl_hours)
        self.jwt_secret = _resolve_jwt_secret(jwt_secret, secret_file_path)

    @staticmethod
    def _serialize_user(row: UserAccountRecord) -> Dict[str, Any]:
        return row.to_dict(exclude={"password_hash", "deleted_at"})

    def _issue_jwt_session(
        self,
        sess,
        user_row: UserAccountRecord,
        now: datetime,
        previous_tokens: Optional[Iterable[str]] = None,
    ) -> tuple[str, str, datetime, int, bool]:
        """
        Expire + log out any active prior cookie/header session AND any other active
        session held by this account (single-location enforcement), then mint a fresh HS256 JWT.
        """
        previous_cookie_revoked = False
        revoked_count = 0

        def _expire_and_revoke(row: UserSessionRecord) -> None:
            nonlocal revoked_count
            if row.revoked_at is None:
                row.revoked_at = now
                row.expires_at = min(_ensure_utc(row.expires_at), now)
                revoked_count += 1

        # 1) If client presented an active cookie / bearer JWT while requesting a new JWT,
        #    immediately expire & log out that prior session (even if for another user).
        seen_prev_hashes: set[str] = set()
        for raw_prev in previous_tokens or ():
            tok = str(raw_prev or "").strip()
            if not tok:
                continue
            try:
                prev_payload = _decode_hs256_jwt(tok, self.jwt_secret, verify_exp=False)
                prev_key = _hash_token(str(prev_payload["jti"]))
            except AuthUnauthorizedError:
                prev_key = _hash_token(tok)
            if prev_key in seen_prev_hashes:
                continue
            seen_prev_hashes.add(prev_key)
            prev_rows = sess.scalars(
                select(UserSessionRecord).where(
                    UserSessionRecord.token_hash == prev_key,
                    UserSessionRecord.revoked_at.is_(None),
                )
            ).all()
            for prow in prev_rows:
                _expire_and_revoke(prow)
                previous_cookie_revoked = True

        # 2) Single-location enforcement: invalidate every other active session for this user.
        prior_user_rows = sess.scalars(
            select(UserSessionRecord).where(
                UserSessionRecord.user_id == user_row.id,
                UserSessionRecord.revoked_at.is_(None),
            )
        ).all()
        for urow in prior_user_rows:
            _expire_and_revoke(urow)

        jti = secrets.token_hex(16)
        expires_at = now + timedelta(seconds=self.session_ttl_seconds)
        payload = {
            "sub": str(user_row.id),
            "jti": jti,
            "email": user_row.email,
            "role": user_row.role.value,
            "iat": int(now.timestamp()),
            "exp": int(expires_at.timestamp()),
        }
        jwt_token = _encode_hs256_jwt(payload, self.jwt_secret)
        sess.add(
            UserSessionRecord(
                user_id=user_row.id,
                token_hash=_hash_token(jti),
                expires_at=expires_at,
            )
        )
        return jwt_token, jti, expires_at, revoked_count, previous_cookie_revoked

    def ensure_demo_user(self) -> None:
        """Seed one verified demo operator account idempotently for live evaluation."""
        try:
            with self.db.session() as sess:
                existing = sess.scalar(
                    select(UserAccountRecord).where(
                        UserAccountRecord.email == DEMO_USER_EMAIL,
                        UserAccountRecord.deleted_at.is_(None),
                    )
                )
                if existing is not None:
                    return
                sess.add(
                    UserAccountRecord(
                        email=DEMO_USER_EMAIL,
                        full_name=DEMO_USER_NAME,
                        organization="INFERA SenseFusion Observatory",
                        role=UserRole.OPERATOR,
                        password_hash=generate_password_hash(DEMO_USER_SECRET),
                        is_demo=True,
                    )
                )
        except Exception:
            # Never crash app boot if DB isn't ready
            pass

    def register(
        self,
        *,
        full_name: Any,
        email: Any,
        password: Any,
        confirm_password: Any = None,
        organization: Any = "INFERA Observatory",
        role: Any = UserRole.OPERATOR.value,
        previous_tokens: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Validate signup fields, create account in DB, and issue a signed JWT session."""
        field_errors: Dict[str, str] = {}

        clean_name, name_err = _validate_full_name(full_name)
        if name_err:
            field_errors["full_name"] = name_err

        clean_email, email_err = _validate_email(email)
        if email_err:
            field_errors["email"] = email_err

        pw_str = str(password or "")
        pw_err = _validate_password_policy(pw_str)
        if pw_err:
            field_errors["password"] = pw_err

        if confirm_password is not None and str(confirm_password) != pw_str:
            field_errors["confirm_password"] = "Passwords do not match."

        raw_role = str(role or UserRole.OPERATOR.value).strip().lower()
        try:
            canon_role = UserRole(raw_role)
        except ValueError:
            canon_role = UserRole.OPERATOR
            field_errors["role"] = "Role must be 'operator' or 'reviewer'."

        clean_org = " ".join(str(organization or "").split())[:120] or "INFERA Observatory"

        if field_errors:
            first_msg = next(iter(field_errors.values()))
            raise AuthValidationError(first_msg, fields=field_errors)

        assert clean_email is not None and clean_name is not None
        now = utc_now()

        with self.db.session() as sess:
            existing = sess.scalar(
                select(UserAccountRecord).where(UserAccountRecord.email == clean_email)
            )
            if existing is not None and existing.deleted_at is None:
                raise AuthConflictError(f"An account for '{clean_email}' already exists.")

            user_row = UserAccountRecord(
                email=clean_email,
                full_name=clean_name,
                organization=clean_org,
                role=canon_role,
                password_hash=generate_password_hash(pw_str),
                is_demo=False,
                last_login_at=now,
            )
            sess.add(user_row)
            sess.flush()

            jwt_token, jti, expires_at, revoked_prev, prev_cookie_revoked = self._issue_jwt_session(
                sess, user_row, now, previous_tokens=previous_tokens
            )

        return {
            "authenticated": True,
            "user": self._serialize_user(user_row),
            "token": jwt_token,
            "token_type": "jwt",
            "session_id": jti,
            "expires_at": expires_at.isoformat(),
            "previous_session_logged_out": bool(prev_cookie_revoked or revoked_prev > 0),
            "revoked_previous_sessions": revoked_prev,
        }

    def login(
        self,
        *,
        email: Any,
        password: Any,
        previous_tokens: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Verify email + password, expire prior cookie/location sessions, and issue a fresh JWT."""
        field_errors: Dict[str, str] = {}
        clean_email, email_err = _validate_email(email)
        if email_err:
            field_errors["email"] = email_err
        pw_str = str(password or "")
        if not pw_str:
            field_errors["password"] = "Password is required."

        if field_errors:
            raise AuthValidationError(next(iter(field_errors.values())), fields=field_errors)

        assert clean_email is not None
        now = utc_now()

        with self.db.session() as sess:
            user_row = sess.scalar(
                select(UserAccountRecord).where(
                    UserAccountRecord.email == clean_email,
                    UserAccountRecord.deleted_at.is_(None),
                )
            )
            if user_row is None or not check_password_hash(user_row.password_hash, pw_str):
                raise AuthUnauthorizedError("Invalid email or password.")

            user_row.last_login_at = now
            jwt_token, jti, expires_at, revoked_prev, prev_cookie_revoked = self._issue_jwt_session(
                sess, user_row, now, previous_tokens=previous_tokens
            )

        return {
            "authenticated": True,
            "user": self._serialize_user(user_row),
            "token": jwt_token,
            "token_type": "jwt",
            "session_id": jti,
            "expires_at": expires_at.isoformat(),
            "previous_session_logged_out": bool(prev_cookie_revoked or revoked_prev > 0),
            "revoked_previous_sessions": revoked_prev,
        }

    def verify_session(self, raw_token: Optional[str]) -> Dict[str, Any]:
        """Validate HS256 JWT signature, exp claim, single-location DB lock, and revocation state."""
        tok = str(raw_token or "").strip()
        if not tok:
            raise AuthUnauthorizedError("No active session token supplied.")

        now = utc_now()
        payload = _decode_hs256_jwt(tok, self.jwt_secret, verify_exp=True, now_ts=now.timestamp())
        jti = str(payload["jti"])
        thash = _hash_token(jti)

        with self.db.session() as sess:
            sess_row = sess.scalar(
                select(UserSessionRecord)
                .options(selectinload(UserSessionRecord.user))
                .where(UserSessionRecord.token_hash == thash)
            )
            if sess_row is None or sess_row.user is None or sess_row.user.deleted_at is not None:
                raise AuthUnauthorizedError("Session invalid or no longer active.")
            if str(sess_row.user_id) != str(payload.get("sub")):
                raise AuthUnauthorizedError("JWT subject mismatch.")
            if sess_row.revoked_at is not None:
                raise AuthUnauthorizedError(
                    "Session logged out because this account signed in from another location or renewed its token."
                )
            if _ensure_utc(sess_row.expires_at) <= now:
                raise AuthUnauthorizedError("Session expired. Please sign in again.")

            return {
                "authenticated": True,
                "user": self._serialize_user(sess_row.user),
                "expires_at": _ensure_utc(sess_row.expires_at).isoformat(),
                "token_type": "jwt",
                "session_id": jti,
            }

    def logout(self, raw_token: Optional[str]) -> bool:
        """Revoke and immediately expire active JWT session in DB."""
        tok = str(raw_token or "").strip()
        if not tok:
            return False
        now = utc_now()
        try:
            payload = _decode_hs256_jwt(tok, self.jwt_secret, verify_exp=False)
            thash = _hash_token(str(payload["jti"]))
        except AuthUnauthorizedError:
            thash = _hash_token(tok)
        with self.db.session() as sess:
            sess_row = sess.scalar(
                select(UserSessionRecord).where(
                    UserSessionRecord.token_hash == thash,
                    UserSessionRecord.revoked_at.is_(None),
                )
            )
            if sess_row is None:
                return False
            sess_row.revoked_at = now
            sess_row.expires_at = min(_ensure_utc(sess_row.expires_at), now)
            return True
