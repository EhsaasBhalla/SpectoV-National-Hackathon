"""Dataset profile schema and declared corruption preset routes."""

from __future__ import annotations

from flask import Blueprint, jsonify

from app.extensions import get_container
from infera_core.constants import (
    CALIBRATION_VERSION,
    CLASS_NAMES,
    CORRUPTION_PRESETS,
    COUNT_BUCKETS,
    INPUT_SCHEMA_VERSION,
    MODEL_CONTRACT_VERSION,
    PREPROCESS_VERSION,
    SENSOR_DISPLAY_NAMES,
    SENSOR_ORDER,
)

dataset_bp = Blueprint("datasets", __name__, url_prefix="/api/v1")


@dataset_bp.get("/datasets")
def get_datasets():
    c = get_container()
    bundle = c.model_manager.get_active_bundle()
    contract = bundle.model_contract if bundle is not None else {}
    sensor_schema = bundle.sensor_schema if bundle is not None else {}
    drives = c.replay_service.list_drives()

    return jsonify(
        {
            "dataset_profiles": contract.get("dataset_profiles", ["cmht-core3", "cmht-exact6"]),
            "contract_version": contract.get("contract_version", MODEL_CONTRACT_VERSION),
            "preprocess_version": contract.get("preprocess_version", PREPROCESS_VERSION),
            "calibration_version": contract.get("calibration_version", CALIBRATION_VERSION),
            "input_schema_version": contract.get("input_schema_version", INPUT_SCHEMA_VERSION),
            "supported_modalities": contract.get("sensor_order", list(SENSOR_ORDER)),
            "sensor_display_names": dict(SENSOR_DISPLAY_NAMES),
            "class_names": contract.get("class_names", list(CLASS_NAMES)),
            "count_buckets": contract.get("count_buckets", list(COUNT_BUCKETS)),
            "sensor_schema": sensor_schema,
            "drives": drives,
            "label_provenance": (
                "CMHT 2D/3D target counts derive from LiDAR-annotated 3D detections; "
                "cmht-exact6 is evaluated strictly within-drive (dusk_clear_0)."
            ),
        }
    )


@dataset_bp.get("/presets")
def get_presets():
    return jsonify(
        {
            "sensor_order": list(SENSOR_ORDER),
            "sensor_display_names": dict(SENSOR_DISPLAY_NAMES),
            "corruption_presets": dict(CORRUPTION_PRESETS),
            "severity_levels": [1, 2, 3],
            "quick_masks": {
                "all_six": {s: True for s in SENSOR_ORDER},
                "core_three_only": {s: (s in ("rgb", "thermal", "lidar")) for s in SENSOR_ORDER},
                "drop_rgb": {s: (s != "rgb") for s in SENSOR_ORDER},
                "drop_lidar": {s: (s != "lidar") for s in SENSOR_ORDER},
                "thermal_radar_only": {s: (s in ("thermal", "radar_cmht")) for s in SENSOR_ORDER},
                "zero_evidence_abstain": {s: False for s in SENSOR_ORDER},
            },
        }
    )
