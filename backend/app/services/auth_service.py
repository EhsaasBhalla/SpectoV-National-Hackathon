"""User account validation, salted password hashing, and DB session management."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import re
import secrets
from typing import Any, Dict, Optional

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
    salted password storage, and revocable session tokens.
    """

    def __init__(self, db_manager: DatabaseEngineManager, session_ttl_hours: int = 24):
        self.db = db_manager
        self.session_ttl_hours = max(1, int(session_ttl_hours))

    @staticmethod
    def _serialize_user(row: UserAccountRecord) -> Dict[str, Any]:
        return row.to_dict(exclude={"password_hash", "deleted_at"})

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
    ) -> Dict[str, Any]:
        """Validate signup fields, create account in DB, and issue a session token."""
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
        raw_token = secrets.token_urlsafe(32)
        expires_at = now + timedelta(hours=self.session_ttl_hours)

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

            sess.add(
                UserSessionRecord(
                    user_id=user_row.id,
                    token_hash=_hash_token(raw_token),
                    expires_at=expires_at,
                )
            )

        return {
            "authenticated": True,
            "user": self._serialize_user(user_row),
            "token": raw_token,
            "expires_at": expires_at.isoformat(),
        }

    def login(self, *, email: Any, password: Any) -> Dict[str, Any]:
        """Verify email syntax + salted password hash in DB and issue a revocable session."""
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
        raw_token = secrets.token_urlsafe(32)
        expires_at = now + timedelta(hours=self.session_ttl_hours)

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
            sess.add(
                UserSessionRecord(
                    user_id=user_row.id,
                    token_hash=_hash_token(raw_token),
                    expires_at=expires_at,
                )
            )

        return {
            "authenticated": True,
            "user": self._serialize_user(user_row),
            "token": raw_token,
            "expires_at": expires_at.isoformat(),
        }

    def verify_session(self, raw_token: Optional[str]) -> Dict[str, Any]:
        """Validate session token against active, unexpired DB session records."""
        tok = str(raw_token or "").strip()
        if not tok:
            raise AuthUnauthorizedError("No active session token supplied.")

        now = utc_now()
        thash = _hash_token(tok)
        with self.db.session() as sess:
            sess_row = sess.scalar(
                select(UserSessionRecord)
                .options(selectinload(UserSessionRecord.user))
                .where(UserSessionRecord.token_hash == thash)
            )
            if (
                sess_row is None
                or sess_row.revoked_at is not None
                or _ensure_utc(sess_row.expires_at) <= now
                or sess_row.user is None
                or sess_row.user.deleted_at is not None
            ):
                raise AuthUnauthorizedError("Session expired or invalid.")

            return {
                "authenticated": True,
                "user": self._serialize_user(sess_row.user),
                "expires_at": _ensure_utc(sess_row.expires_at).isoformat(),
            }

    def logout(self, raw_token: Optional[str]) -> bool:
        """Revoke active session token in DB immediately."""
        tok = str(raw_token or "").strip()
        if not tok:
            return False
        now = utc_now()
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
            return True
