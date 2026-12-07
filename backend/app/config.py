"""Validated environment configuration and standard/render_free deploy profile switch."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

from infera_core.enums import DeployProfile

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


def normalize_database_url(raw_url: str) -> str:
    """Normalize Heroku/Neon postgres:// scheme into SQLAlchemy postgresql+psycopg2:// cleanly."""
    url = raw_url.strip()
    if url.startswith("postgres://"):
        return "postgresql://" + url[len("postgres://"):]
    return url


def mask_database_url(url: str) -> str:
    """Redact credentials before logging or returning database health info."""
    return re.sub(r":([^:@/\s]+)@", ":***@", url)


@dataclass(frozen=True)
class ProfileBudget:
    """Runtime resource bounds determined cleanly by INFERA_DEPLOY_PROFILE."""

    profile: DeployProfile
    keep_live_rollback_in_memory: bool
    torch_num_threads: int
    replay_shard_lru_max: int
    preview_lru_max: int
    session_health_lru_max: int
    max_recovery_steps: int
    db_pool_size: int
    db_max_overflow: int
    run_retention_limit: int

    @classmethod
    def for_profile(cls, profile: DeployProfile) -> "ProfileBudget":
        if profile == DeployProfile.RENDER_FREE:
            return cls(
                profile=profile,
                keep_live_rollback_in_memory=False,
                torch_num_threads=1,
                replay_shard_lru_max=8,
                preview_lru_max=16,
                session_health_lru_max=32,
                max_recovery_steps=10,
                db_pool_size=2,
                db_max_overflow=2,
                run_retention_limit=100,
            )
        return cls(
            profile=DeployProfile.STANDARD,
            keep_live_rollback_in_memory=True,
            torch_num_threads=0,
            replay_shard_lru_max=64,
            preview_lru_max=128,
            session_health_lru_max=256,
            max_recovery_steps=30,
            db_pool_size=5,
            db_max_overflow=10,
            run_retention_limit=500,
        )

    def to_public_dict(self) -> dict:
        return {
            "deploy_profile": self.profile.value,
            "keep_live_rollback_in_memory": self.keep_live_rollback_in_memory,
            "torch_num_threads": self.torch_num_threads,
            "replay_shard_lru_max": self.replay_shard_lru_max,
            "preview_lru_max": self.preview_lru_max,
            "max_recovery_steps": self.max_recovery_steps,
            "db_pool_size": self.db_pool_size,
            "run_retention_limit": self.run_retention_limit,
        }


@dataclass(frozen=True)
class DatabaseSettings:
    url: str = field(repr=False)
    fallback_to_sqlite: bool
    fallback_sqlite_path: Path
    pool_pre_ping: bool = True
    pool_recycle: int = 300
    connect_timeout: int = 10

    def validate(self) -> None:
        if not self.url:
            raise ConfigurationError("DATABASE_URL must not be empty.")

    def to_public_dict(self) -> dict:
        scheme = self.url.split(":", 1)[0] if ":" in self.url else "unknown"
        return {
            "dialect": scheme,
            "target_masked": mask_database_url(self.url),
            "fallback_to_sqlite": self.fallback_to_sqlite,
            "pool_pre_ping": self.pool_pre_ping,
            "pool_recycle": self.pool_recycle,
        }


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
    sync_replay_bundle: bool = False
    replay_artifact_name: str = "infera-replay-bundle"
    replay_ref: str = "latest-replay"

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
            "sync_replay_bundle": self.sync_replay_bundle,
            "replay_artifact_name": self.replay_artifact_name,
            "replay_ref": self.replay_ref,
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
class LlmSettings:
    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_model: str = "gemini-flash-lite-latest"

    def to_public_dict(self) -> dict:
        return {
            "configured": bool(self.gemini_api_key),
            "model": self.gemini_model,
            "provider": "gemini" if self.gemini_api_key else "local_grounded",
        }


@dataclass(frozen=True)
class AppSettings:
    wandb: WandbSettings
    auth: AuthSettings
    replay: ReplaySettings
    database: DatabaseSettings
    budget: ProfileBudget
    llm: LlmSettings = field(default_factory=LlmSettings)

    def validate(self) -> None:
        self.wandb.validate()
        self.auth.validate()
        self.database.validate()


def load_settings(backend_root: Path | None = None, load_env_file: bool = True) -> AppSettings:
    """Build and validate AppSettings from environment variables (and optional local .env)."""
    root = backend_root or Path(__file__).resolve().parents[1]
    if load_env_file and load_dotenv is not None:
        env_path = root / ".env"
        if env_path.exists():
            load_dotenv(dotenv_path=env_path, override=False)

    raw_profile = (
        os.getenv("INFERA_DEPLOY_PROFILE")
        or os.getenv("SERVE_PROFILE")
        or DeployProfile.STANDARD.value
    ).strip().lower()
    try:
        profile = DeployProfile(raw_profile)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid INFERA_DEPLOY_PROFILE '{raw_profile}'; expected 'standard' or 'render_free'."
        ) from exc
    budget = ProfileBudget.for_profile(profile)

    cache_raw = os.getenv("MODEL_LOCAL_CACHE", "./model_cache")
    local_raw = os.getenv("LOCAL_ARTIFACT_DIR", "./local_artifacts/model_export")
    replay_raw = os.getenv("REPLAY_BUNDLE_DIR", "./local_artifacts/replay_bundle")
    db_sqlite_raw = os.getenv("DB_FALLBACK_SQLITE_PATH", "./local_artifacts/infera_state.db")

    def _resolve(p_str: str) -> Path:
        p = Path(p_str)
        return p if p.is_absolute() else (root / p).resolve()

    fallback_sqlite = _resolve(db_sqlite_raw)
    default_db_url = f"sqlite:///{fallback_sqlite.as_posix()}"
    raw_db_url = os.getenv("DATABASE_URL")
    db_url = normalize_database_url(raw_db_url) if (raw_db_url and raw_db_url.strip()) else default_db_url

    db_cfg = DatabaseSettings(
        url=db_url,
        fallback_to_sqlite=_parse_bool(os.getenv("DB_FALLBACK_TO_SQLITE"), True),
        fallback_sqlite_path=fallback_sqlite,
    )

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
            ("production", "best-validation", "candidate", "staging", "v2-masked-latent", "v3-grandmaster"),
        ),
        api_key=(os.getenv("WANDB_API_KEY") or "").strip() or None,
        sync_replay_bundle=_parse_bool(os.getenv("WANDB_SYNC_REPLAY_BUNDLE"), False),
        replay_artifact_name=(os.getenv("WANDB_REPLAY_ARTIFACT") or "infera-replay-bundle").strip(),
        replay_ref=(os.getenv("WANDB_REPLAY_REF") or "latest-replay").strip(),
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

    llm_cfg = LlmSettings(
        gemini_api_key=(os.getenv("GEMINI_API_KEY") or "").strip() or None,
        gemini_model=(os.getenv("GEMINI_MODEL") or "gemini-flash-lite-latest").strip() or "gemini-flash-lite-latest",
    )

    settings = AppSettings(wandb=wandb_cfg, auth=auth_cfg, replay=replay_cfg, database=db_cfg, budget=budget, llm=llm_cfg)
    settings.validate()
    return settings
