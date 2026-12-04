"""Shared INFERA constants aligned verbatim with the training notebook contract."""

from typing import Dict, List, Tuple

PROJECT_NAME = "infera"
CHALLENGE_LABEL = "INFERA Adaptive Multimodal Platform"
TAGLINE = "Perception Beyond Sensor Failure."

SENSOR_ORDER: List[str] = ["rgb", "thermal", "lidar", "radar_cmht", "imu", "gps"]
CORE3_SENSORS: List[str] = ["rgb", "thermal", "lidar"]

SENSOR_DISPLAY_NAMES: Dict[str, str] = {
    "rgb": "RGB Camera",
    "thermal": "Thermal IR",
    "lidar": "LiDAR 3D",
    "radar_cmht": "mmWave Radar",
    "imu": "IMU Inertial",
    "gps": "GPS / GNSS",
}

CLASS_NAMES: List[str] = ["Car", "Truck", "Van", "Pedestrian", "Bus", "LongVehicle"]
COUNT_BUCKETS: List[str] = ["0", "1", "2+"]

SYNC_GRADES: Tuple[str, ...] = ("EXACT", "APPROXIMATE", "UNSAFE", "MISSING")
SYNC_GRADE_TO_ID: Dict[str, int] = {g: i for i, g in enumerate(SYNC_GRADES)}
SYNC_ELIGIBILITY_WEIGHT: Dict[str, float] = {
    "EXACT": 1.0,
    "APPROXIMATE": 0.35,
    "UNSAFE": 0.0,
    "MISSING": 0.0,
}

HEALTH_STATES: Tuple[str, ...] = (
    "HEALTHY",
    "DEGRADED",
    "MISSING",
    "STALE",
    "MALFORMED",
    "UNSYNCED",
    "RECOVERING",
    "UNKNOWN",
)

TELEMETRY_STATUSES: Tuple[str, ...] = ("OBSERVED", "STALE", "UNAVAILABLE")
PROVENANCE_STATUSES: Tuple[str, ...] = ("INFERRED", "ABSTAINED")

MODEL_CONTRACT_VERSION = "infera-inference-v1"
PREPROCESS_VERSION = "preprocess-v1"
CALIBRATION_VERSION = "calibration-v1"
INPUT_SCHEMA_VERSION = "cmht-schema-v1"

CORRUPTION_PRESETS: Dict[str, List[str]] = {
    "rgb": ["blur", "noise", "exposure", "occlusion"],
    "thermal": ["contrast_loss", "saturation", "noise"],
    "lidar": ["point_dropout", "jitter", "range_truncation"],
    "radar_cmht": ["point_dropout", "jitter", "range_truncation"],
    "imu": ["noise", "frozen"],
    "gps": ["jitter", "jump"],
}

SENSOR_ALIASES: Dict[str, str] = {
    "radar": "radar_cmht",
    "radar_cmht": "radar_cmht",
    "rgb": "rgb",
    "thermal": "thermal",
    "ir": "thermal",
    "lidar": "lidar",
    "imu": "imu",
    "gps": "gps",
}


def canonical_sensor_name(name: str) -> str:
    """Resolve UI or alias sensor names (e.g. 'radar') to canonical schema keys."""
    key = str(name).strip().lower()
    return SENSOR_ALIASES.get(key, key)
