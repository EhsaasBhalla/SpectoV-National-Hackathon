"""Reusable SQLAlchemy 2.0 ORM mixins and service telemetry mixins."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional, Set
import uuid

from sqlalchemy import DateTime, Float, String
from sqlalchemy.orm import Mapped, mapped_column


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_uuid_str() -> str:
    return str(uuid.uuid4())


class UUIDPrimaryKeyMixin:
    """36-character UUID primary key mixin compatible across PostgreSQL and SQLite."""

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid_str)


class TimestampMixin:
    """Indexed UTC created_at and auto-updated updated_at timestamp mixin."""

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)


class SoftDeleteMixin:
    """Soft-archival support without blocking row locks."""

    deleted_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True, index=True)

    @property
    def is_deleted(self) -> bool:
        return self.deleted_at is not None

    def mark_deleted(self) -> None:
        self.deleted_at = utc_now()


class LatencyTrackableMixin:
    """Adds uniform latency_ms column to timed inference/simulation records."""

    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)


class SerializableMixin:
    """O(F) column serializer handling Enums and datetimes safely without recursion."""

    def to_dict(self, exclude: Optional[Set[str]] = None) -> Dict[str, Any]:
        skip = exclude or set()
        result: Dict[str, Any] = {}
        mapper = getattr(self, "__table__", None)
        if mapper is None:
            return result
        for col in mapper.columns:
            name = col.name
            if name in skip:
                continue
            val = getattr(self, name)
            if isinstance(val, Enum):
                result[name] = val.value
            elif isinstance(val, datetime):
                result[name] = val.isoformat()
            else:
                result[name] = val
        return result
