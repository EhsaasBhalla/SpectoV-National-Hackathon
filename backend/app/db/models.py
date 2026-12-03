"""Normalized, indexed SQLAlchemy ORM models compatible with Neon PostgreSQL and SQLite."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import Enum as SAEnum, Float, ForeignKey, Index, Integer, JSON, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.db.mixins import (
    LatencyTrackableMixin,
    SerializableMixin,
    SoftDeleteMixin,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)
from infera_core.enums import (
    AuditAction,
    AuditStatus,
    DecisionType,
    InferenceMode,
    ProvenanceStatus,
    SensorName,
    SupportTier,
    UncertaintyBand,
)


def _portable_enum(enum_cls):
    return SAEnum(enum_cls, native_enum=False, values_callable=lambda obj: [e.value for e in obj])


class Base(DeclarativeBase):
    pass


class InferenceRunRecord(Base, UUIDPrimaryKeyMixin, TimestampMixin, SoftDeleteMixin, LatencyTrackableMixin, SerializableMixin):
    __tablename__ = "inference_runs"
    __table_args__ = (
        Index("ix_runs_drive_sample_created", "drive_id", "sample_id", "created_at"),
        Index("ix_runs_created_active", "created_at", "deleted_at"),
    )

    run_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    drive_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    sample_id: Mapped[str] = mapped_column(String(160), index=True, nullable=False)
    sample_timestamp: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    model_ref: Mapped[str] = mapped_column(String(160), index=True, nullable=False)
    calibration_ref: Mapped[str] = mapped_column(String(96), nullable=False)

    decision: Mapped[DecisionType] = mapped_column(_portable_enum(DecisionType), index=True, nullable=False)
    abstain_reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    support_tier: Mapped[SupportTier] = mapped_column(_portable_enum(SupportTier), nullable=False)
    mode: Mapped[InferenceMode] = mapped_column(_portable_enum(InferenceMode), nullable=False, default=InferenceMode.ACCURACY_FIRST)
    uncertainty_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    requested_mask_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    corruption_preset_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    scene_state_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    sensor_status_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    baseline_snapshot_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)

    provenance_items: Mapped[List["ProvenanceRecord"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        lazy="selectin",
    )


class ProvenanceRecord(Base, UUIDPrimaryKeyMixin, TimestampMixin, SerializableMixin):
    __tablename__ = "run_provenance"
    __table_args__ = (
        Index("ix_prov_run_field", "run_id", "field_name"),
    )

    run_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("inference_runs.run_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    field_name: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    count_bucket: Mapped[str] = mapped_column(String(24), nullable=False)
    presence_prob: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    bucket_probs_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False)
    provenance_status: Mapped[ProvenanceStatus] = mapped_column(_portable_enum(ProvenanceStatus), nullable=False)
    uncertainty_band: Mapped[UncertaintyBand] = mapped_column(_portable_enum(UncertaintyBand), nullable=False)
    uncertainty_score: Mapped[float] = mapped_column(Float, nullable=False)
    sources_json: Mapped[List[str]] = mapped_column(JSON, nullable=False, default=list)
    gate_weights_json: Mapped[Dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    run: Mapped[InferenceRunRecord] = relationship(back_populates="provenance_items")


class RecoverySimulationRecord(Base, UUIDPrimaryKeyMixin, TimestampMixin, LatencyTrackableMixin, SerializableMixin):
    __tablename__ = "recovery_simulations"
    __table_args__ = (
        Index("ix_recovery_clip_created", "clip_drive_id", "created_at"),
    )

    sim_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    clip_drive_id: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    faulty_sensor: Mapped[SensorName] = mapped_column(_portable_enum(SensorName), nullable=False)
    fault_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    outage_start: Mapped[int] = mapped_column(Integer, nullable=False)
    outage_end: Mapped[int] = mapped_column(Integer, nullable=False)
    n_steps: Mapped[int] = mapped_column(Integer, nullable=False)
    recovered_steps: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    model_ref: Mapped[str] = mapped_column(String(160), nullable=False)
    steps_json: Mapped[List[Dict[str, Any]]] = mapped_column(JSON, nullable=False)


class ModelAuditEventRecord(Base, UUIDPrimaryKeyMixin, TimestampMixin, SerializableMixin):
    __tablename__ = "model_audit_events"
    __table_args__ = (
        Index("ix_audit_action_created", "action", "created_at"),
    )

    action: Mapped[AuditAction] = mapped_column(_portable_enum(AuditAction), index=True, nullable=False)
    actor: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    artifact_name: Mapped[str] = mapped_column(String(128), nullable=False)
    reference: Mapped[str] = mapped_column(String(128), nullable=False)
    version: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    status: Mapped[AuditStatus] = mapped_column(_portable_enum(AuditStatus), index=True, nullable=False)
    source_kind: Mapped[str] = mapped_column(String(32), nullable=False, default="unknown")
    detail: Mapped[str] = mapped_column(Text, nullable=False, default="")
