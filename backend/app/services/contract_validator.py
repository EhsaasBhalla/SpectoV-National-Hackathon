"""API compatibility checks for loaded model contracts, schemas, calibration, and V3/multi-domain rules."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

from infera_core.domains.registry import DomainPackRegistry, get_default_domain_registry


class ContractValidationError(ValueError):
    """Raised when an artifact's model contract, schema, or calibration conflicts with this API."""


class ModelContractValidator:
    """Validate that a candidate artifact directory conforms to resolved DomainPack schemas and calibration."""

    def __init__(self, domain_registry: Optional[DomainPackRegistry] = None):
        self.domain_registry = domain_registry or get_default_domain_registry()

    def validate(self, artifact_dir: Path) -> Dict[str, Any]:
        root = Path(artifact_dir)
        contract = self._read_json(root / "model_contract.json", "model_contract.json")
        model_cfg = self._read_json(root / "model_config.json", "model_config.json")
        calibration = self._read_json(root / "calibration.json", "calibration.json")
        norm = self._read_json(root / "normalization.json", "normalization.json")
        health = self._read_json(root / "health_thresholds.json", "health_thresholds.json")
        sensor_schema_path = root / "sensor_schema.json"
        sensor_schema = self._read_json(sensor_schema_path, "sensor_schema.json") if sensor_schema_path.exists() else {}

        try:
            pack = self.domain_registry.resolve_from_contract(contract, sensor_schema=sensor_schema)
        except Exception as exc:
            raise ContractValidationError(f"Unsupported or invalid domain contract: {exc}") from exc

        if contract.get("contract_version") != pack.contract_version:
            raise ContractValidationError(
                f"Unsupported contract_version '{contract.get('contract_version')}', expected '{pack.contract_version}'."
            )
        if contract.get("preprocess_version") != pack.preprocess_version:
            raise ContractValidationError(
                f"Unsupported preprocess_version '{contract.get('preprocess_version')}', expected '{pack.preprocess_version}'."
            )
        if contract.get("calibration_version") != pack.calibration_version:
            raise ContractValidationError(
                f"Unsupported calibration_version '{contract.get('calibration_version')}', expected '{pack.calibration_version}'."
            )
        if contract.get("sensor_order") != list(pack.sensor_order):
            raise ContractValidationError(
                f"Incompatible sensor_order {contract.get('sensor_order')}, expected {list(pack.sensor_order)}."
            )
        if contract.get("class_names") != list(pack.class_names):
            raise ContractValidationError(
                f"Incompatible class_names {contract.get('class_names')}, expected {list(pack.class_names)}."
            )
        if contract.get("count_buckets") != list(pack.output_buckets):
            raise ContractValidationError(
                f"Incompatible count_buckets {contract.get('count_buckets')}, expected {list(pack.output_buckets)}."
            )
        profiles = contract.get("dataset_profiles")
        if not isinstance(profiles, list) or not profiles:
            raise ContractValidationError("model_contract.json must declare at least one supported profile.")

        exp_classes = len(pack.class_names)
        exp_buckets = len(pack.output_buckets)
        if int(model_cfg.get("num_classes", -1)) != exp_classes:
            raise ContractValidationError("model_config.json num_classes mismatch.")
        if int(model_cfg.get("num_buckets", -1)) != exp_buckets:
            raise ContractValidationError("model_config.json num_buckets mismatch.")

        has_image_stream = any(m.handler_type == "image_2d" for m in pack.modality_specs)
        if has_image_stream or "image_size" in model_cfg:
            if int(model_cfg.get("image_size", 0)) < 16:
                raise ContractValidationError("model_config.json image_size must be >= 16.")

        temp = calibration.get("temperature")
        if not isinstance(temp, (int, float)) or not math.isfinite(float(temp)) or float(temp) <= 0.0:
            raise ContractValidationError(f"Invalid calibration temperature: {temp}")
        thresh = calibration.get("abstain_uncertainty_threshold")
        if not isinstance(thresh, (int, float)) or not (0.0 < float(thresh) <= 1.0):
            raise ContractValidationError(f"Invalid abstain_uncertainty_threshold: {thresh}")

        bias = calibration.get("class_logit_bias")
        if bias is not None:
            if (
                not isinstance(bias, list)
                or len(bias) != exp_classes
                or any(
                    not isinstance(row, list)
                    or len(row) != exp_buckets
                    or any(not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in row)
                    for row in bias
                )
            ):
                raise ContractValidationError(
                    f"calibration.json class_logit_bias must be a finite {exp_classes}x{exp_buckets} matrix."
                )

        for req_norm in pack.required_normalization_keys():
            if req_norm not in norm:
                raise ContractValidationError(f"normalization.json missing '{req_norm}'.")
        if "max_age_ms" not in health or not isinstance(health.get("max_age_ms"), dict):
            raise ContractValidationError("health_thresholds.json missing 'max_age_ms'.")
        for hf_key in ("max_rgb_hf_mad", "max_thermal_hf_mad"):
            if hf_key in health and health[hf_key] is not None:
                val = health[hf_key]
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
                    raise ContractValidationError(f"Invalid health_thresholds.{hf_key}: {val}")

        return {
            "domain_id": pack.domain_id,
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
