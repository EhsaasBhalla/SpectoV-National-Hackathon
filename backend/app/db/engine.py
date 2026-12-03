"""SQLAlchemy Engine manager for Neon PostgreSQL (SSL pooled) with automatic SQLite fallback."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import threading
from typing import Any, Dict, Iterator, Optional

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import DatabaseSettings, ProfileBudget, mask_database_url
from app.db.models import Base


def _is_sqlite_url(url: str) -> bool:
    return url.lower().startswith("sqlite:")


class DatabaseEngineManager:
    """
    Manages database connectivity for Neon PostgreSQL and local SQLite without
    allowing transient cloud database outages to crash application startup.
    """

    def __init__(self, settings: DatabaseSettings, budget: ProfileBudget):
        self.settings = settings
        self.budget = budget
        self._lock = threading.RLock()
        self._engine: Optional[Engine] = None
        self._session_factory: Optional[sessionmaker[Session]] = None
        self._active_url: str = settings.url
        self._db_mode: str = "uninitialized"
        self._last_error: Optional[str] = None

    def initialize(self) -> str:
        """Create engine, verify connection with SELECT 1, initialize schema cleanly."""
        with self._lock:
            primary_url = self.settings.url
            try:
                engine = self._build_engine(primary_url)
                with engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                Base.metadata.create_all(engine)
                self._engine = engine
                self._session_factory = sessionmaker(bind=engine, expire_on_commit=False, class_=Session)
                self._active_url = primary_url
                self._db_mode = "sqlite" if _is_sqlite_url(primary_url) else "postgres"
                self._last_error = None
                return self._db_mode
            except Exception as primary_exc:
                if self.settings.fallback_to_sqlite and not _is_sqlite_url(primary_url):
                    try:
                        fb_url = f"sqlite:///{self.settings.fallback_sqlite_path.as_posix()}"
                        self.settings.fallback_sqlite_path.parent.mkdir(parents=True, exist_ok=True)
                        fb_engine = self._build_engine(fb_url)
                        with fb_engine.connect() as conn:
                            conn.execute(text("SELECT 1"))
                        Base.metadata.create_all(fb_engine)
                        self._engine = fb_engine
                        self._session_factory = sessionmaker(bind=fb_engine, expire_on_commit=False, class_=Session)
                        self._active_url = fb_url
                        self._db_mode = "sqlite_fallback"
                        self._last_error = (
                            f"Primary database unreachable ({mask_database_url(str(primary_exc))}); using sqlite_fallback."
                        )
                        return self._db_mode
                    except Exception as fb_exc:
                        self._last_error = f"Primary and SQLite file fallback failed ({fb_exc}); switching to memory DB."
                mem_engine = self._build_engine("sqlite:///:memory:")
                Base.metadata.create_all(mem_engine)
                self._engine = mem_engine
                self._session_factory = sessionmaker(bind=mem_engine, expire_on_commit=False, class_=Session)
                self._active_url = "sqlite:///:memory:"
                self._db_mode = "sqlite_memory_fallback"
                if self._last_error is None:
                    self._last_error = mask_database_url(str(primary_exc))
                return self._db_mode

    def _build_engine(self, url: str) -> Engine:
        if _is_sqlite_url(url):
            if url.endswith(":memory:"):
                return create_engine(
                    url,
                    connect_args={"check_same_thread": False},
                    poolclass=StaticPool,
                )
            sqlite_file = url.replace("sqlite:///", "", 1)
            Path(sqlite_file).parent.mkdir(parents=True, exist_ok=True)
            return create_engine(url, connect_args={"check_same_thread": False})

        return create_engine(
            url,
            pool_size=self.budget.db_pool_size,
            max_overflow=self.budget.db_max_overflow,
            pool_pre_ping=self.settings.pool_pre_ping,
            pool_recycle=self.settings.pool_recycle,
            connect_args={"connect_timeout": self.settings.connect_timeout},
        )

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Yield a transactional SQLAlchemy Session."""
        if self._session_factory is None:
            self.initialize()
        assert self._session_factory is not None
        sess = self._session_factory()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()

    def health_check(self) -> Dict[str, Any]:
        """Execute an O(1) ping query and return sanitized database status."""
        if self._engine is None:
            self.initialize()
        assert self._engine is not None
        ok = False
        err = self._last_error
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            ok = True
        except Exception as exc:
            err = mask_database_url(str(exc))
        return {
            "status": "HEALTHY" if ok else "DEGRADED",
            "mode": self._db_mode,
            "dialect": self._engine.dialect.name if self._engine is not None else "unknown",
            "summary_label": "SQLite Local Store" if "sqlite" in self._db_mode else "Managed PostgreSQL (TLS)",
            "target_masked": mask_database_url(self._active_url),
            "fallback_to_sqlite": bool(self.settings.fallback_to_sqlite),
            "pool_pre_ping": bool(self.settings.pool_pre_ping),
            "connected": ok,
            "detail": err,
        }

    def dispose(self) -> None:
        with self._lock:
            if self._engine is not None:
                self._engine.dispose()
                self._engine = None
                self._session_factory = None
