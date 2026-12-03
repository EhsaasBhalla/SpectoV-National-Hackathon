"""Shared INFERA multimodal inference, sensor health, preprocessing, and provenance package."""

from infera_core.constants import (
    CALIBRATION_VERSION,
    CHALLENGE_LABEL,
    CLASS_NAMES,
    CORE3_SENSORS,
    CORRUPTION_PRESETS,
    COUNT_BUCKETS,
    HEALTH_STATES,
    INPUT_SCHEMA_VERSION,
    MODEL_CONTRACT_VERSION,
    PREPROCESS_VERSION,
    PROJECT_NAME,
    SENSOR_ORDER,
    SYNC_ELIGIBILITY_WEIGHT,
    SYNC_GRADES,
    TAGLINE,
    canonical_sensor_name,
)
from infera_core.health import (
    SensorRecoveryStateMachine,
    apply_sensor_corruption,
    compute_sensor_health_and_quality,
)
from infera_core.models import (
    InferaEnsembleWrapper,
    InferaMultiModalNet,
    apply_temperature,
    compute_scene_uncertainty,
    load_infera_model_from_dir,
)
from infera_core.preprocessing import load_shard_tensors, prepare_model_batch
from infera_core.provenance import (
    build_inference_provenance,
    classify_telemetry_status,
    compute_support_tier,
)

__all__ = [
    "CALIBRATION_VERSION",
    "CHALLENGE_LABEL",
    "CLASS_NAMES",
    "CORE3_SENSORS",
    "CORRUPTION_PRESETS",
    "COUNT_BUCKETS",
    "HEALTH_STATES",
    "INPUT_SCHEMA_VERSION",
    "MODEL_CONTRACT_VERSION",
    "PREPROCESS_VERSION",
    "PROJECT_NAME",
    "SENSOR_ORDER",
    "SYNC_ELIGIBILITY_WEIGHT",
    "SYNC_GRADES",
    "TAGLINE",
    "canonical_sensor_name",
    "SensorRecoveryStateMachine",
    "apply_sensor_corruption",
    "compute_sensor_health_and_quality",
    "InferaEnsembleWrapper",
    "InferaMultiModalNet",
    "apply_temperature",
    "compute_scene_uncertainty",
    "load_infera_model_from_dir",
    "load_shard_tensors",
    "prepare_model_batch",
    "build_inference_provenance",
    "classify_telemetry_status",
    "compute_support_tier",
]
