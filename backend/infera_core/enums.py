"""Canonical domain, runtime health, provenance, and deployment enums shared across INFERA."""

from __future__ import annotations

from enum import Enum


class StrEnumMixin(str, Enum):
    """Base mixin ensuring Enum serializes directly to string values."""

    def __str__(self) -> str:
        return str(self.value)


class SensorName(StrEnumMixin):
    RGB = "rgb"
    THERMAL = "thermal"
    LIDAR = "lidar"
    RADAR_CMHT = "radar_cmht"
    IMU = "imu"
    GPS = "gps"


class SynchronyGrade(StrEnumMixin):
    EXACT = "EXACT"
    APPROXIMATE = "APPROXIMATE"
    UNSAFE = "UNSAFE"
    MISSING = "MISSING"


class HealthState(StrEnumMixin):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    MISSING = "MISSING"
    STALE = "STALE"
    MALFORMED = "MALFORMED"
    UNSYNCED = "UNSYNCED"
    RECOVERING = "RECOVERING"
    UNKNOWN = "UNKNOWN"


class TelemetryStatus(StrEnumMixin):
    OBSERVED = "OBSERVED"
    STALE = "STALE"
    UNAVAILABLE = "UNAVAILABLE"


class ProvenanceStatus(StrEnumMixin):
    INFERRED = "INFERRED"
    ABSTAINED = "ABSTAINED"


class InformationState(StrEnumMixin):
    """Mandatory 4-state epistemic taxonomy for SNH-AI-04."""

    OBSERVED = "OBSERVED"
    INFERRED = "INFERRED"
    UNCERTAIN = "UNCERTAIN"
    REVALIDATED = "REVALIDATED"


class DecisionType(StrEnumMixin):
    ESTIMATE = "ESTIMATE"
    ABSTAIN = "ABSTAIN"


class SupportTier(StrEnumMixin):
    EXACT_SIX = "exact_six"
    FULL_CORE = "full_core"
    PARTIAL_CORE = "partial_core"
    AUXILIARY_ONLY = "auxiliary_only"
    NONE = "none"


class UncertaintyBand(StrEnumMixin):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class InferenceMode(StrEnumMixin):
    ACCURACY_FIRST = "accuracy_first"
    FAST = "fast"


class DeployProfile(StrEnumMixin):
    STANDARD = "standard"
    RENDER_FREE = "render_free"


class AuditAction(StrEnumMixin):
    ACTIVATE = "activate"
    REFRESH = "refresh"
    ROLLBACK = "rollback"
    ACTIVATE_REJECTED = "activate_rejected"
    STARTUP = "startup"
    STARTUP_FALLBACK = "startup_fallback"
    STARTUP_DEGRADED = "startup_degraded"


class AuditStatus(StrEnumMixin):
    ACTIVATED = "activated"
    REJECTED = "rejected"
    DEGRADED_UNLOADED = "degraded_unloaded"


class UserRole(StrEnumMixin):
    OPERATOR = "operator"
    REVIEWER = "reviewer"
