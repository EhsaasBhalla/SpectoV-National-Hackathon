"""Declarative DomainPack model defining sensors, taxonomy, priors, and UI/report metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from infera_core.modalities.handlers import ModalitySpec


def generic_context_signal(sample_tensors: Dict[str, np.ndarray], pack: "DomainPack") -> str:
    """Assess coarse frame motion/activity state from timeseries or vector sensors when present."""
    for spec in pack.modality_specs:
        arr = sample_tensors.get(spec.tensor_key)
        if arr is None:
            continue
        if spec.handler_type == "vector_telemetry" and spec.config.get("kinematic_gps", False):
            if len(arr) >= 3 and np.isfinite(arr[2]) and abs(float(arr[2])) > 0.3:
                return "ego_moving"
        elif spec.handler_type == "timeseries_1d":
            if np.isfinite(arr).all() and len(arr) >= 2:
                return "ego_moving" if float(arr.std(axis=0).max()) > 0.08 else "ego_stationary"
    return "unknown"


def generic_support_tier(sensor_health: Dict[str, Dict[str, Any]], pack: "DomainPack") -> str:
    """Classify modality support tier dynamically across any sensor_order/core_sensors."""
    avail_flags = {s: bool(sensor_health.get(s, {}).get("available", False)) for s in pack.sensor_order}
    if not any(avail_flags.values()):
        return "none"
    if pack.sensor_order and all(
        avail_flags[s] and str(sensor_health.get(s, {}).get("synchrony_grade", "")).upper() == "EXACT"
        for s in pack.sensor_order
    ):
        return "exact_six"
    core = pack.core_sensors or pack.sensor_order[:3]
    core_avail = sum(1 for s in core if avail_flags.get(s, False))
    if core and core_avail == len(core):
        return "full_core"
    if core_avail > 0:
        return "partial_core"
    return "auxiliary_only"


@dataclass(frozen=True)
class DomainPack:
    """
    Domain-specific configuration and adapter pack consumed by core INFERA engines.

    Adding a new domain (robotics, UAV, industrial IIoT, medical telemetry) requires registering
    a DomainPack rather than modifying core fusion, calibration, ABSTAIN, or provenance flows.
    """

    domain_id: str
    display_name: str
    description: str
    modality_specs: Tuple[ModalitySpec, ...]
    core_sensors: Tuple[str, ...]
    aliases: Dict[str, str]
    class_names: Tuple[str, ...]
    output_buckets: Tuple[str, ...]
    dataset_profiles: Tuple[str, ...]
    input_schema_version: str = "infera-schema-v1"
    contract_version: str = "infera-inference-v1"
    preprocess_version: str = "preprocess-v1"
    calibration_version: str = "calibration-v1"
    profile_cards: Tuple[Dict[str, Any], ...] = ()
    cross_modal_coupling: Dict[str, Dict[str, float]] = field(default_factory=dict)
    lost_information_map: Dict[str, str] = field(default_factory=dict)
    limitations_map: Dict[str, str] = field(default_factory=dict)
    fallback_health_cfg: Dict[str, Any] = field(default_factory=dict)
    quick_masks: Dict[str, Dict[str, bool]] = field(default_factory=dict)
    quick_mask_labels: Dict[str, str] = field(default_factory=dict)
    overview_scenarios: Tuple[Dict[str, Any], ...] = ()
    failure_lab_scenarios: Tuple[Dict[str, Any], ...] = ()
    recovery_scenarios: Tuple[Dict[str, Any], ...] = ()
    compare_scenarios: Tuple[Dict[str, Any], ...] = ()
    canonical_subset_masks: Dict[str, Tuple[str, List[str]]] = field(default_factory=dict)
    mask_chart_labels: Dict[str, str] = field(default_factory=dict)
    terminology: Dict[str, str] = field(default_factory=dict)
    narrative_templates: Dict[str, str] = field(default_factory=dict)
    extra_required_norm_keys: Tuple[str, ...] = ()
    aux_preview_group: Optional[Dict[str, Any]] = None
    context_signal_fn: Optional[Callable[[Dict[str, np.ndarray], "DomainPack"], str]] = None
    support_tier_fn: Optional[Callable[[Dict[str, Dict[str, Any]], "DomainPack"], str]] = None

    def __post_init__(self) -> None:
        spec_map = {m.sensor_id: m for m in self.modality_specs}
        object.__setattr__(self, "_spec_by_id", spec_map)

    @property
    def sensor_order(self) -> Tuple[str, ...]:
        return tuple(m.sensor_id for m in self.modality_specs)

    @property
    def sensor_display_names(self) -> Dict[str, str]:
        return {m.sensor_id: m.display_name for m in self.modality_specs}

    @property
    def sensor_short_labels(self) -> Dict[str, str]:
        return {m.sensor_id: m.short_label for m in self.modality_specs}

    @property
    def corruption_presets(self) -> Dict[str, List[str]]:
        return {m.sensor_id: list(m.corruption_presets) for m in self.modality_specs}

    @property
    def default_degradation(self) -> Dict[str, Dict[str, Any]]:
        return {m.sensor_id: dict(m.default_degradation) for m in self.modality_specs if m.default_degradation}

    @property
    def default_sensor_unit_assumption(self) -> Dict[str, Dict[str, float]]:
        return {
            m.sensor_id: {"cost_usd": m.unit_cost_usd, "power_w": m.power_w}
            for m in self.modality_specs
        }

    @property
    def report_visual_modalities(self) -> Tuple[str, ...]:
        return tuple(m.sensor_id for m in self.modality_specs if m.viewer_type == "image_2d")

    def get_modality(self, sensor_id: str) -> ModalitySpec:
        canon = self.canonical_sensor_name(sensor_id)
        spec_map: Dict[str, ModalitySpec] = getattr(self, "_spec_by_id")
        if canon not in spec_map:
            raise KeyError(f"Unknown sensor '{sensor_id}' (canonical '{canon}') in domain '{self.domain_id}'.")
        return spec_map[canon]

    def canonical_sensor_name(self, name: str) -> str:
        key = str(name or "").strip().lower()
        return self.aliases.get(key, key)

    def assess_context(self, sample_tensors: Dict[str, np.ndarray]) -> str:
        if self.context_signal_fn is not None:
            return self.context_signal_fn(sample_tensors, self)
        return generic_context_signal(sample_tensors, self)

    def classify_support_tier(self, sensor_health: Dict[str, Dict[str, Any]]) -> str:
        if self.support_tier_fn is not None:
            return self.support_tier_fn(sensor_health, self)
        return generic_support_tier(sensor_health, self)

    def encoder_sensor_configs(self) -> List[Dict[str, Any]]:
        """Serialize ordered stream specs for InferaMultiModalNet dynamic encoder setup."""
        return [
            {
                "sensor_id": m.sensor_id,
                "handler_type": m.handler_type,
                "tensor_key": m.tensor_key,
                "mask_key": m.mask_key,
                "default_shape": list(m.default_shape),
                "config": dict(m.config),
            }
            for m in self.modality_specs
        ]

    def required_normalization_keys(self) -> Tuple[str, ...]:
        keys: List[str] = list(self.extra_required_norm_keys)
        for m in self.modality_specs:
            for nk in m.norm_keys:
                if nk not in keys:
                    keys.append(nk)
        return tuple(keys)

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "display_name": self.display_name,
            "description": self.description,
            "sensor_order": list(self.sensor_order),
            "core_sensors": list(self.core_sensors),
            "aliases": dict(self.aliases),
            "sensor_display_names": self.sensor_display_names,
            "sensor_short_labels": self.sensor_short_labels,
            "sensors": [m.to_public_dict() for m in self.modality_specs],
            "class_names": list(self.class_names),
            "count_buckets": list(self.output_buckets),
            "dataset_profiles": list(self.dataset_profiles),
            "profile_cards": [dict(c) for c in self.profile_cards],
            "corruption_presets": self.corruption_presets,
            "quick_masks": {k: dict(v) for k, v in self.quick_masks.items()},
            "quick_mask_labels": dict(self.quick_mask_labels),
            "overview_scenarios": [dict(s) for s in self.overview_scenarios],
            "failure_lab_scenarios": [dict(s) for s in self.failure_lab_scenarios],
            "recovery_scenarios": [dict(s) for s in self.recovery_scenarios],
            "compare_scenarios": [dict(s) for s in self.compare_scenarios],
            "terminology": dict(self.terminology),
            "default_sensor_unit_assumption": self.default_sensor_unit_assumption,
            "label_provenance": self.narrative_templates.get("label_provenance", ""),
        }
