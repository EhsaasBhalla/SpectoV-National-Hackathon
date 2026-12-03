"""Validated environment configuration for INFERA backend (never exposes secrets)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional at import time
    load_dotenv = None


class ConfigurationError(ValueError):
    """Raised when backend runtime settings fail validation."""


def _parse_bool(raw: str | None, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _parse_csv(raw: str | None, default: Tuple[str, ...]) -> Tuple[str, ...]:
    if raw is None or not raw.strip():
        return default
    items = tuple(p.strip() for p in raw.split(",") if p.strip())
    return items or default


@dataclass(frozen=True)
class WandbSettings:
    enabled: bool
    entity: str | None
    project: str
    artifact_name: str
    model_ref: str
    auto_fetch_on_start: bool
    allow_latest: bool
    fallback_enabled: bool
    local_cache_dir: Path
    local_artifact_dir: Path
    allowed_refs: Tuple[str, ...]
    api_key: str | None = field(default=None, repr=False)

    def validate(self) -> None:
        if not self.artifact_name:
            raise ConfigurationError("WANDB_MODEL_ARTIFACT must not be empty.")
        if not self.model_ref:
            raise ConfigurationError("WANDB_MODEL_REF must not be empty.")
        if self.model_ref.lower() == "latest" and not self.allow_latest:
            raise ConfigurationError(
                "WANDB_MODEL_REF='latest' is rejected when WANDB_ALLOW_LATEST is false. "
                "Pin a version (e.g. 'v7') or approved alias ('candidate', 'production')."
            )

    def to_public_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "entity": self.entity,
            "project": self.project,
            "artifact_name": self.artifact_name,
            "configured_ref": self.model_ref,
            "auto_fetch_on_start": self.auto_fetch_on_start,
            "allow_latest": self.allow_latest,
            "fallback_enabled": self.fallback_enabled,
            "api_key_configured": bool(self.api_key),
            "allowed_refs": list(self.allowed_refs),
        }


@dataclass(frozen=True)
class AuthSettings:
    mode: str
    admin_token: str | None = field(default=None, repr=False)
    rate_limit_per_min: int = 30

    def validate(self) -> None:
        if self.mode not in ("local_dev", "token"):
            raise ConfigurationError(f"Unsupported AUTH_MODE '{self.mode}'; expected 'local_dev' or 'token'.")
        if self.mode == "token" and (not self.admin_token or len(self.admin_token.strip()) < 8):
            raise ConfigurationError("AUTH_MODE='token' requires ADMIN_API_TOKEN (at least 8 characters).")

    def to_public_dict(self) -> dict:
        return {
            "mode": self.mode,
            "admin_token_configured": bool(self.admin_token),
            "rate_limit_per_min": self.rate_limit_per_min,
        }


@dataclass(frozen=True)
class ReplaySettings:
    replay_bundle_dir: Path
    cors_allowed_origins: Tuple[str, ...]

    def to_public_dict(self) -> dict:
        return {
            "replay_bundle_exists": (self.replay_bundle_dir / "replay_index.json").exists(),
            "cors_allowed_origins": list(self.cors_allowed_origins),
        }


@dataclass(frozen=True)
class AppSettings:
    wandb: WandbSettings
    auth: AuthSettings
    replay: ReplaySettings

    def validate(self) -> None:
        self.wandb.validate()
        self.auth.validate()


def load_settings(backend_root: Path | None = None, load_env_file: bool = True) -> AppSettings:
    """Build and validate AppSettings from environment variables (and optional local .env)."""
    root = backend_root or Path(__file__).resolve().parents[1]
    if load_env_file and load_dotenv is not None:
        env_path = root / ".env"
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)

    cache_raw = os.getenv("MODEL_LOCAL_CACHE", "./model_cache")
    local_raw = os.getenv("LOCAL_ARTIFACT_DIR", "./local_artifacts/model_export")
    replay_raw = os.getenv("REPLAY_BUNDLE_DIR", "./local_artifacts/replay_bundle")

    def _resolve(p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else (root / p).resolve()

    wandb_cfg = WandbSettings(
        enabled=_parse_bool(os.getenv("WANDB_ENABLED"), False),
        entity=(os.getenv("WANDB_ENTITY") or "").strip() or None,
        project=(os.getenv("WANDB_PROJECT") or "infera").strip(),
        artifact_name=(os.getenv("WANDB_MODEL_ARTIFACT") or "infera-model").strip(),
        model_ref=(os.getenv("WANDB_MODEL_REF") or "candidate").strip(),
        auto_fetch_on_start=_parse_bool(os.getenv("WANDB_AUTO_FETCH_ON_START"), False),
        allow_latest=_parse_bool(os.getenv("WANDB_ALLOW_LATEST"), False),
        fallback_enabled=_parse_bool(os.getenv("MODEL_FALLBACK_ENABLED"), True),
        local_cache_dir=_resolve(cache_raw),
        local_artifact_dir=_resolve(local_raw),
        allowed_refs=_parse_csv(
            os.getenv("MODEL_ALLOWED_REFS"),
            ("production", "best-validation", "candidate", "staging"),
        ),
        api_key=(os.getenv("WANDB_API_KEY") or "").strip() or None,
    )

    auth_cfg = AuthSettings(
        mode=(os.getenv("AUTH_MODE") or "local_dev").strip().lower(),
        admin_token=(os.getenv("ADMIN_API_TOKEN") or "").strip() or None,
        rate_limit_per_min=max(1, int(os.getenv("ADMIN_RATE_LIMIT_PER_MIN", "30"))),
    )

    replay_cfg = ReplaySettings(
        replay_bundle_dir=_resolve(replay_raw),
        cors_allowed_origins=_parse_csv(
            os.getenv("CORS_ALLOWED_ORIGINS"),
            ("http://localhost:5173", "http://127.0.0.1:5173"),
        ),
    )

    settings = AppSettings(wandb=wandb_cfg, auth=auth_cfg, replay=replay_cfg)
    settings.validate()
    return settings
