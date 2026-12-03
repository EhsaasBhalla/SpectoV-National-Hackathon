"""API compatibility checks for loaded model contracts, schemas, and calibration files."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

from infera_core.constants import (
    CALIBRATION_VERSION,
    CLASS_NAMES,
    COUNT_BUCKETS,
    MODEL_CONTRACT_VERSION,
    PREPROCESS_VERSION,
    SENSOR_ORDER,
)


class ContractValidationError(ValueError):
    """Raised when an artifact's model contract, schema, or calibration conflicts with this API."""


class ModelContractValidator:
    """Validate that a candidate artifact directory conforms to API-supported schemas."""

    def validate(self, artifact_dir: Path) -> Dict[str, Any]:
        root = Path(artifact_dir)
        contract = self._read_json(root / "model_contract.json", "model_contract.json")
        model_cfg = self._read_json(root / "model_config.json", "model_config.json")
        calibration = self._read_json(root / "calibration.json", "calibration.json")
        norm = self._read_json(root / "normalization.json", "normalization.json")
        health = self._read_json(root / "health_thresholds.json", "health_thresholds.json")

        if contract.get("contract_version") != MODEL_CONTRACT_VERSION:
            raise ContractValidationError(
                f"Unsupported contract_version '{contract.get('contract_version')}', expected '{MODEL_CONTRACT_VERSION}'."
            )
        if contract.get("preprocess_version") != PREPROCESS_VERSION:
            raise ContractValidationError(
                f"Unsupported preprocess_version '{contract.get('preprocess_version')}', expected '{PREPROCESS_VERSION}'."
            )
        if contract.get("calibration_version") != CALIBRATION_VERSION:
            raise ContractValidationError(
                f"Unsupported calibration_version '{contract.get('calibration_version')}', expected '{CALIBRATION_VERSION}'."
            )
        if contract.get("sensor_order") != SENSOR_ORDER:
            raise ContractValidationError(
                f"Incompatible sensor_order {contract.get('sensor_order')}, expected {SENSOR_ORDER}."
            )
        if contract.get("class_names") != CLASS_NAMES:
            raise ContractValidationError(
                f"Incompatible class_names {contract.get('class_names')}, expected {CLASS_NAMES}."
            )
        if contract.get("count_buckets") != COUNT_BUCKETS:
            raise ContractValidationError(
                f"Incompatible count_buckets {contract.get('count_buckets')}, expected {COUNT_BUCKETS}."
            )
        profiles = contract.get("dataset_profiles")
        if not isinstance(profiles, list) or not profiles:
            raise ContractValidationError("model_contract.json must declare at least one supported profile.")

        if int(model_cfg.get("num_classes", -1)) != len(CLASS_NAMES):
            raise ContractValidationError("model_config.json num_classes mismatch.")
        if int(model_cfg.get("num_buckets", -1)) != len(COUNT_BUCKETS):
            raise ContractValidationError("model_config.json num_buckets mismatch.")
        if int(model_cfg.get("image_size", 0)) < 16:
            raise ContractValidationError("model_config.json image_size must be >= 16.")

        temp = calibration.get("temperature")
        if not isinstance(temp, (int, float)) or not math.isfinite(float(temp)) or float(temp) <= 0.0:
            raise ContractValidationError(f"Invalid calibration temperature: {temp}")
        thresh = calibration.get("abstain_uncertainty_threshold")
        if not isinstance(thresh, (int, float)) or not (0.0 < float(thresh) <= 1.0):
            raise ContractValidationError(f"Invalid abstain_uncertainty_threshold: {thresh}")

        for req_norm in ("rgb_mean", "rgb_std", "thermal_mean", "thermal_std", "lidar_scale", "radar_scale"):
            if req_norm not in norm:
                raise ContractValidationError(f"normalization.json missing '{req_norm}'.")
        if "max_age_ms" not in health:
            raise ContractValidationError("health_thresholds.json missing 'max_age_ms'.")

        return {
            "contract": contract,
            "model_config": model_cfg,
            "calibration": calibration,
            "normalization": norm,
            "health_thresholds": health,
        }

    @staticmethod
    def _read_json(path: Path, label: str) -> Dict[str, Any]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ContractValidationError(f"Failed parsing {label}: {exc}") from exc
        if not isinstance(data, dict):
            raise ContractValidationError(f"{label} must decode to a JSON object.")
        return data
