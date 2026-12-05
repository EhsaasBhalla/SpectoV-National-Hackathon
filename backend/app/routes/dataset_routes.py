"""Dataset profile schema and declared corruption preset routes."""

from __future__ import annotations

from flask import Blueprint, jsonify

from app.extensions import get_container
from infera_core.constants import (
    CALIBRATION_VERSION,
    INPUT_SCHEMA_VERSION,
    MODEL_CONTRACT_VERSION,
    PREPROCESS_VERSION,
)

dataset_bp = Blueprint("datasets", __name__, url_prefix="/api/v1")


def _active_domain_pack(c):
    bundle = c.model_manager.get_active_bundle()
    return bundle.domain_pack if bundle is not None else c.replay_service.get_domain_pack()


def _sanitize_sensor_schema(obj):
    """Strip internal training filesystem paths while preserving shapes, counts, and channel specs."""
    if isinstance(obj, dict):
        return {
            k: _sanitize_sensor_schema(v)
            for k, v in obj.items()
            if k not in ("dir", "path", "timestamp_file")
        }
    if isinstance(obj, list):
        return [_sanitize_sensor_schema(v) for v in obj]
    return obj


@dataset_bp.get("/datasets")
def get_datasets():
    c = get_container()
    bundle = c.model_manager.get_active_bundle()
    pack = _active_domain_pack(c)
    contract = bundle.model_contract if bundle is not None else {}
    sensor_schema = _sanitize_sensor_schema(bundle.sensor_schema) if bundle is not None else {}
    health_thresholds = dict(bundle.health_thresholds) if bundle is not None else {}
    model_config = (
        {k: v for k, v in bundle.model_config.items() if k != "state_dict"}
        if bundle is not None
        else {}
    )
    drives = c.replay_service.list_drives()
    pub = pack.to_public_dict()

    return jsonify(
        {
            "domain_id": pack.domain_id,
            "domain_pack": pub,
            "dataset_profiles": contract.get("dataset_profiles", list(pack.dataset_profiles)),
            "contract_version": contract.get("contract_version", pack.contract_version or MODEL_CONTRACT_VERSION),
            "preprocess_version": contract.get("preprocess_version", pack.preprocess_version or PREPROCESS_VERSION),
            "calibration_version": contract.get("calibration_version", pack.calibration_version or CALIBRATION_VERSION),
            "input_schema_version": contract.get("input_schema_version", pack.input_schema_version or INPUT_SCHEMA_VERSION),
            "supported_modalities": contract.get("sensor_order", list(pack.sensor_order)),
            "sensor_display_names": pack.sensor_display_names,
            "class_names": contract.get("class_names", list(pack.class_names)),
            "count_buckets": contract.get("count_buckets", list(pack.output_buckets)),
            "sensor_schema": sensor_schema,
            "health_thresholds": health_thresholds,
            "model_config": model_config,
            "drives": drives,
            "label_provenance": (
                contract.get("label_provenance")
                or pub.get("label_provenance")
                or "Domain-validated reference annotations (held-out replay verification)."
            ),
        }
    )


@dataset_bp.get("/presets")
def get_presets():
    c = get_container()
    pack = _active_domain_pack(c)
    return jsonify(
        {
            "domain_id": pack.domain_id,
            "sensor_order": list(pack.sensor_order),
            "sensor_display_names": pack.sensor_display_names,
            "corruption_presets": pack.corruption_presets,
            "severity_levels": [1, 2, 3],
            "quick_masks": {k: dict(v) for k, v in pack.quick_masks.items()},
            "quick_mask_labels": dict(pack.quick_mask_labels),
        }
    )
