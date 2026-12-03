"""Admin authentication guard and bounded per-client rate limiter for Flask endpoints."""

from __future__ import annotations

from collections import OrderedDict, deque
from functools import wraps
import hmac
import logging
import threading
import time
from typing import Callable, Deque, Optional

from flask import current_app, g, jsonify, request

logger = logging.getLogger(__name__)


class AdminRateLimiter:
    """Thread-safe bounded sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_per_minute: int = 30, max_clients: int = 1024):
        self.max_per_minute = max(1, int(max_per_minute))
        self.max_clients = max(32, int(max_clients))
        self._lock = threading.RLock()
        self._buckets: OrderedDict[str, Deque[float]] = OrderedDict()

    def allow(self, client_id: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) for client_id over a 60s window."""
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            q = self._buckets.get(client_id)
            if q is None:
                q = deque()
                self._buckets[client_id] = q
                while len(self._buckets) > self.max_clients:
                    self._buckets.popitem(last=False)
            else:
                self._buckets.move_to_end(client_id)

            while q and q[0] < cutoff:
                q.popleft()

            if len(q) >= self.max_per_minute:
                retry_after = max(1, int(60.0 - (now - q[0])) + 1)
                return False, retry_after

            q.append(now)
            return True, 0


def _extract_presented_token() -> Optional[str]:
    x_token = request.headers.get("X-Admin-Token")
    if x_token and x_token.strip():
        return x_token.strip()
    auth_hdr = request.headers.get("Authorization", "")
    if auth_hdr.lower().startswith("bearer "):
        tok = auth_hdr[7:].strip()
        return tok or None
    return None


def extract_actor(default: str = "admin") -> str:
    raw = request.headers.get("X-Actor", default)
    clean = "".join(ch for ch in str(raw).strip()[:48] if ch.isalnum() or ch in ("_", "-", "."))
    return clean or default


def require_admin_auth(fn: Callable):
    """Enforce AUTH_MODE ('local_dev' or 'token') and sliding-window admin rate limits."""

    @wraps(fn)
    def wrapper(*args, **kwargs):
        container = current_app.extensions["infera"]
        client_ip = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0].strip()

        allowed, retry_after = container.rate_limiter.allow(client_ip)
        if not allowed:
            return (
                jsonify({"error": "rate_limit_exceeded", "detail": "Too many admin requests; retry shortly."}),
                429,
                {"Retry-After": str(retry_after)},
            )

        auth_cfg = container.settings.auth
        if auth_cfg.mode == "local_dev":
            g.admin_actor = extract_actor("local_dev_operator")
            return fn(*args, **kwargs)

        presented = _extract_presented_token()
        expected = auth_cfg.admin_token or ""
        if not presented or not expected or not hmac.compare_digest(presented.encode("utf-8"), expected.encode("utf-8")):
            logger.warning("Rejected unauthorized admin request to %s from %s", request.path, client_ip)
            container.model_manager._record_audit(
                action="activate_rejected",
                actor="unauthorized_client",
                artifact_name=container.settings.wandb.artifact_name,
                reference=request.path,
                version=None,
                status="rejected",
                source_kind="auth_guard",
                detail=f"Unauthorized admin attempt on {request.path}",
            )
            return jsonify({"error": "unauthorized", "detail": "Valid X-Admin-Token or Bearer token is required."}), 401

        g.admin_actor = extract_actor("admin_token")
        return fn(*args, **kwargs)

    return wrapper
