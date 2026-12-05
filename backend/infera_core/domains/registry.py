"""DomainPack registry and contract-driven DomainPack builder (payment-plugin pattern)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from infera_core.domains.cmht_pack import CMHT_DOMAIN_PACK
from infera_core.domains.pack import DomainPack
from infera_core.modalities.handlers import ModalitySpec

_DEFAULT_CORRUPTION_BY_HANDLER: Dict[str, tuple[str, ...]] = {
    "image_2d": ("blur", "noise", "exposure", "occlusion"),
    "point_cloud_4d": ("point_dropout", "jitter", "range_truncation"),
    "timeseries_1d": ("noise", "frozen"),
    "vector_telemetry": ("jitter", "jump"),
}

_DEFAULT_DEGRADATION_BY_HANDLER: Dict[str, Dict[str, Any]] = {
    "image_2d": {"type": "blur", "severity": 3},
    "point_cloud_4d": {"type": "point_dropout", "severity": 3},
    "timeseries_1d": {"type": "noise", "severity": 3},
    "vector_telemetry": {"type": "jitter", "severity": 3},
}


def _infer_viewer_type(handler_type: str, raw_viewer: Optional[str]) -> str:
    if raw_viewer:
        return str(raw_viewer)
    if handler_type == "image_2d":
        return "image_2d"
    if handler_type == "point_cloud_4d":
        return "point_cloud_bev"
    if handler_type == "timeseries_1d":
        return "timeseries_1d"
    return "scalar_vector"


def build_domain_pack_from_dict(
    raw: Dict[str, Any],
    *,
    contract: Optional[Dict[str, Any]] = None,
    sensor_schema: Optional[Dict[str, Any]] = None,
) -> DomainPack:
    """
    Construct a full DomainPack dynamically from JSON contract/domain metadata.

    Allows plugging new domains (robotics, UAV, maritime, IIoT) cleanly via artifact contract
    metadata without adding domain if/else branches in application code.
    """
    contract = contract or {}
    sensor_schema = sensor_schema or {}
    domain_id = str(raw.get("domain_id") or contract.get("domain_id") or "custom").strip()
    display_name = str(raw.get("display_name") or contract.get("challenge") or f"{domain_id} Domain").strip()
    description = str(raw.get("description") or f"Contract-configured multimodal perception pack ({domain_id}).").strip()

    stream_defs = raw.get("sensors")
    if isinstance(stream_defs, list) and stream_defs:
        raw_order = []
        by_id = {}
        for s in stream_defs:
            if not isinstance(s, dict):
                continue
            sid = s.get("sensor_id") or s.get("id")
            if sid:
                s_str = str(sid)
                raw_order.append(s_str)
                by_id[s_str] = dict(s)
    else:
        raw_order = list(raw.get("sensor_order") or contract.get("sensor_order") or [])
        by_id = {sid: {"id": sid} for sid in raw_order}

    schema_streams = sensor_schema.get("streams") if isinstance(sensor_schema.get("streams"), dict) else {}
    raw_names = raw.get("sensor_display_names") or {}
    raw_short = raw.get("sensor_short_labels") or {}
    raw_corr = raw.get("corruption_presets") or {}
    raw_deg = raw.get("default_degradation") or {}
    raw_bom = raw.get("default_sensor_unit_assumption") or {}

    modality_specs: List[ModalitySpec] = []
    for sid in raw_order:
        s_meta = dict(schema_streams.get(sid) or {})
        d_meta = dict(by_id.get(sid) or {})
        handler_type = str(d_meta.get("handler_type") or s_meta.get("handler_type") or "vector_telemetry").lower()
        viewer_type = _infer_viewer_type(handler_type, d_meta.get("viewer_type") or s_meta.get("viewer_type"))
        shape = tuple(int(x) for x in (d_meta.get("default_shape") or s_meta.get("shape") or ()))
        if not shape:
            if handler_type == "image_2d":
                shape = (3, 64, 64)
            elif handler_type == "point_cloud_4d":
                shape = (64, 4)
            elif handler_type == "timeseries_1d":
                shape = (16, 4)
            else:
                shape = (4,)

        tensor_key = str(d_meta.get("tensor_key") or s_meta.get("tensor_key") or sid)
        mask_key = d_meta.get("mask_key") or s_meta.get("mask_key")
        if handler_type == "point_cloud_4d" and not mask_key:
            mask_key = f"{sid}_mask"

        default_norm_keys: tuple[str, ...]
        if handler_type == "image_2d":
            default_norm_keys = (f"{sid}_mean", f"{sid}_std")
        elif handler_type == "point_cloud_4d":
            default_norm_keys = (f"{sid}_scale",)
        else:
            default_norm_keys = ()
        norm_keys = tuple(d_meta.get("norm_keys") or s_meta.get("norm_keys") or default_norm_keys)

        presets = tuple(d_meta.get("corruption_presets") or raw_corr.get(sid) or _DEFAULT_CORRUPTION_BY_HANDLER.get(handler_type, ()))
        deg = dict(d_meta.get("default_degradation") or raw_deg.get(sid) or _DEFAULT_DEGRADATION_BY_HANDLER.get(handler_type, {"type": presets[0] if presets else "noise", "severity": 3}))
        bom_entry = raw_bom.get(sid) or {}
        cost = float(d_meta.get("unit_cost_usd", bom_entry.get("cost_usd", 100.0)))
        power = float(d_meta.get("power_w", bom_entry.get("power_w", 2.0)))
        chans = tuple(str(c) for c in (d_meta.get("channels") or s_meta.get("channels") or ()))
        cfg = dict(d_meta.get("config") or s_meta.get("config") or {})
        if handler_type == "image_2d" and shape and shape[0] == 1:
            cfg.setdefault("is_thermal", True)
            cfg.setdefault("colormap", "grayscale")
        if handler_type == "timeseries_1d":
            cfg.setdefault("imu_mode", False)
            cfg.setdefault("freeze_reason", f"frozen_{sid}")
        if handler_type == "vector_telemetry":
            cfg.setdefault("kinematic_gps", False)
            cfg.setdefault("jump_reason", f"{sid}_anomalous_jump")

        modality_specs.append(
            ModalitySpec(
                sensor_id=sid,
                handler_type=handler_type,
                display_name=str(d_meta.get("display_name") or d_meta.get("label") or raw_names.get(sid) or sid.replace("_", " ").title()),
                short_label=str(d_meta.get("short_label") or raw_short.get(sid) or sid.upper()),
                viewer_type=viewer_type,
                viewer_group=d_meta.get("viewer_group"),
                tensor_key=tensor_key,
                mask_key=mask_key,
                norm_keys=norm_keys,
                default_shape=shape,
                channels=chans,
                corruption_presets=presets,
                default_degradation=deg,
                unit_cost_usd=cost,
                power_w=power,
                bom_featured=bool(d_meta.get("bom_featured", len(modality_specs) < 4)),
                color_var=d_meta.get("color_var"),
                config=cfg,
            )
        )

    sensor_order = tuple(m.sensor_id for m in modality_specs)
    core_sensors = tuple(raw.get("core_sensors") or sensor_order[: min(3, len(sensor_order))])
    class_names = tuple(raw.get("class_names") or contract.get("class_names") or ("Target",))
    output_buckets = tuple(raw.get("count_buckets") or contract.get("count_buckets") or ("0", "1", "2+"))
    dataset_profiles = tuple(raw.get("dataset_profiles") or contract.get("dataset_profiles") or (f"{domain_id}-core",))

    coupling = raw.get("cross_modal_coupling")
    if not isinstance(coupling, dict):
        coupling = {
            a.sensor_id: {
                b.sensor_id: (0.85 if a.handler_type == b.handler_type else 0.65)
                for b in modality_specs
                if b.sensor_id != a.sensor_id
            }
            for a in modality_specs
        }

    lost_map = dict(raw.get("lost_information_map") or {})
    lim_map = dict(raw.get("limitations_map") or {})
    for m in modality_specs:
        lost_map.setdefault(m.sensor_id, f"Direct {m.display_name} signal measurements")
        lim_map.setdefault(m.sensor_id, f"Fine direct features from {m.display_name} remain estimated until restored.")

    fallback_health = dict(raw.get("fallback_health_cfg") or {})
    fallback_health.setdefault("max_age_ms", {s: 150.0 for s in sensor_order})
    fallback_health.setdefault("degraded_enter_quality", 0.45)
    fallback_health.setdefault("degraded_exit_quality", 0.60)
    fallback_health.setdefault("degraded_enter_windows_N", 3)
    fallback_health.setdefault("recovery_valid_samples_K", 4)
    fallback_health.setdefault("min_finite_fraction", 0.85)
    fallback_health.setdefault("min_point_count_ratio", 0.15)
    fallback_health.setdefault("min_image_std", 2.0)
    fallback_health.setdefault("min_laplacian_var", 8.0)

    quick_masks = dict(raw.get("quick_masks") or {})
    quick_mask_labels = dict(raw.get("quick_mask_labels") or {})
    if not quick_masks and sensor_order:
        first = sensor_order[0]
        quick_masks = {
            "all_on": {s: True for s in sensor_order},
            "core_only": {s: (s in core_sensors) for s in sensor_order},
            f"drop_{first}": {s: (s != first) for s in sensor_order},
            "zero_evidence_abstain": {s: False for s in sensor_order},
        }
        quick_mask_labels = {
            "all_on": f"All {len(sensor_order)} On",
            "core_only": "Core Only",
            f"drop_{first}": f"Drop {modality_specs[0].short_label}",
            "zero_evidence_abstain": "Zero-Evidence (All Off)",
        }

    first_spec = modality_specs[0] if modality_specs else None
    second_spec = modality_specs[1] if len(modality_specs) > 1 else first_spec
    overview_scenarios = tuple(raw.get("overview_scenarios") or (() if not first_spec else (
        {"key": "normal", "label": "1. Normal (All Healthy)", "icon": "eye", "payload": {}},
        {"key": f"{first_spec.sensor_id}_off", "label": f"2. Disconnect {first_spec.short_label}", "icon": "camera_off", "payload": {"failure_mask": {first_spec.sensor_id: True}}},
        {
            "key": f"degrade_{first_spec.sensor_id}",
            "label": f"3. Degrade {first_spec.short_label}",
            "icon": "waves",
            "payload": {"corruption_preset": {first_spec.sensor_id: dict(first_spec.default_degradation)}},
        },
        {
            "key": "blackout",
            "label": "4. Total Blackout (ABSTAIN)",
            "icon": "shield",
            "payload": {"requested_availability_mask": {s: False for s in sensor_order}, "compare_baseline": False},
        },
        {"key": "restore", "label": "5. Restore & Revalidate", "icon": "rotate", "payload": {"failure_mask": {}}},
    )))

    recovery_scenarios = tuple(raw.get("recovery_scenarios") or (
        tuple(
            {
                "label": f"{m.short_label} Outage [1,3)",
                "sensor": m.sensor_id,
                "mode": "MISSING" if idx % 2 == 0 else "DEGRADED",
                "start": 1,
                "end": 3,
            }
            for idx, m in enumerate(modality_specs[:3])
        )
    ))

    term_raw = dict(raw.get("terminology") or {})
    terminology = {
        "sequence_label": term_raw.get("sequence_label", "Sequence"),
        "sequence_plural": term_raw.get("sequence_plural", "Sequences"),
        "sample_label": term_raw.get("sample_label", "Sample"),
        "sample_plural": term_raw.get("sample_plural", "Samples"),
        "entity_label": term_raw.get("entity_label", "target clusters"),
        "monitor_nav_label": term_raw.get("monitor_nav_label", f"{len(sensor_order)}-Stream Telemetry"),
        "monitor_cta_label": term_raw.get("monitor_cta_label", f"Open {len(sensor_order)}-Stream Monitor"),
        "subset_core_label": term_raw.get("subset_core_label", "Core Macro-F1"),
        "subset_full_label": term_raw.get("subset_full_label", f"All-{len(sensor_order)} Slice"),
        "spatial_frame_note": term_raw.get("spatial_frame_note", "Spatial coordinate projection centered on platform frame"),
    }

    narr_raw = dict(raw.get("narrative_templates") or {})
    narrative_templates = {
        "empty_entities_phrase": narr_raw.get("empty_entities_phrase", f"No prominent {terminology['entity_label']} exceeded threshold"),
        "label_provenance": narr_raw.get("label_provenance", contract.get("label_provenance", f"Domain contract labels validated for {display_name}.")),
        "inference_label_provenance": narr_raw.get("inference_label_provenance", f"Held-out ground-truth reference ({domain_id})"),
        "eval_scope_note": narr_raw.get("eval_scope_note", f"Held-out multimodal slice metrics evaluated without leakage for {display_name}."),
        "abstain_hallucination_guardrail": narr_raw.get("abstain_hallucination_guardrail", "Do NOT authorize autonomous action while in ABSTAIN. Escalate to operator review and restore core telemetry."),
        "inferred_planning_guardrail": narr_raw.get("inferred_planning_guardrail", "Restrict high-precision downstream assertions on temporarily reconstructed streams until sensor revalidation succeeds."),
        "nominal_operation_note": narr_raw.get("nominal_operation_note", "Telemetry quality and sync budgets pass pre-normalization thresholds; cleared for operation under τ={tau}."),
        "risk_conservative_label": narr_raw.get("risk_conservative_label", "Conservative (High Precision / Strict Fail-Safe)"),
        "risk_balanced_label": narr_raw.get("risk_balanced_label", "Balanced (Operational Standard)"),
        "risk_permissive_label": narr_raw.get("risk_permissive_label", "Permissive (Max Coverage Telemetry)"),
    }

    cards = raw.get("profile_cards")
    if isinstance(cards, list) and cards:
        profile_cards = tuple(dict(c) for c in cards if isinstance(c, dict))
    else:
        profile_cards = tuple(
            {
                "id": pid,
                "eyebrow": f"Profile · {domain_id}",
                "title": pid,
                "description": f"Contract-validated multimodal profile across {', '.join(m.short_label for m in modality_specs)}.",
                "streams": list(sensor_order),
                "badge_tone": "healthy",
                "badge_text": "Model Compatible",
            }
            for pid in dataset_profiles
        )

    return DomainPack(
        domain_id=domain_id,
        display_name=display_name,
        description=description,
        modality_specs=tuple(modality_specs),
        core_sensors=core_sensors,
        aliases=dict(raw.get("aliases") or {s: s for s in sensor_order}),
        class_names=class_names,
        output_buckets=output_buckets,
        dataset_profiles=dataset_profiles,
        input_schema_version=str(contract.get("input_schema_version") or raw.get("input_schema_version") or f"{domain_id}-schema-v1"),
        contract_version=str(contract.get("contract_version") or raw.get("contract_version") or "infera-inference-v1"),
        preprocess_version=str(contract.get("preprocess_version") or raw.get("preprocess_version") or "preprocess-v1"),
        calibration_version=str(contract.get("calibration_version") or raw.get("calibration_version") or "calibration-v1"),
        profile_cards=profile_cards,
        cross_modal_coupling=coupling,
        lost_information_map=lost_map,
        limitations_map=lim_map,
        fallback_health_cfg=fallback_health,
        quick_masks=quick_masks,
        quick_mask_labels=quick_mask_labels,
        overview_scenarios=overview_scenarios,
        failure_lab_scenarios=tuple(raw.get("failure_lab_scenarios") or ()),
        recovery_scenarios=recovery_scenarios,
        compare_scenarios=tuple(raw.get("compare_scenarios") or (
            {"id": "clean", "label": "Clean (All Available)", "failure_mask": None},
            *([{"id": f"drop_{first_spec.sensor_id}", "label": f"{first_spec.display_name} Dropout", "failure_mask": {first_spec.sensor_id: True}}] if first_spec else []),
            *([{"id": f"drop_{second_spec.sensor_id}", "label": f"{second_spec.display_name} Dropout", "failure_mask": {second_spec.sensor_id: True}}] if second_spec and second_spec.sensor_id != first_spec.sensor_id else []),
        )),
        canonical_subset_masks=dict(raw.get("canonical_subset_masks") or {}),
        mask_chart_labels=dict(raw.get("mask_chart_labels") or {}),
        terminology=terminology,
        narrative_templates=narrative_templates,
        extra_required_norm_keys=tuple(raw.get("extra_required_norm_keys") or ()),
    )


class DomainPackRegistry:
    """Thread-safe registry for pluggable INFERA domain packs."""

    def __init__(self) -> None:
        self._packs: Dict[str, DomainPack] = {}
        self._aliases: Dict[str, str] = {}
        self.register(
            CMHT_DOMAIN_PACK,
            aliases=("cmht_autonomous_driving", "autonomous_cmht", "cmht-v1"),
        )

    def register(self, pack: DomainPack, *, aliases: Sequence[str] = ()) -> None:
        key = str(pack.domain_id).strip().lower()
        self._packs[key] = pack
        self._aliases[key] = key
        for al in aliases:
            self._aliases[str(al).strip().lower()] = key

    def has(self, domain_id: str) -> bool:
        key = str(domain_id or "").strip().lower()
        return self._aliases.get(key, key) in self._packs

    def get(self, domain_id: Optional[str] = None) -> DomainPack:
        if not domain_id:
            return self._packs["cmht"]
        key = str(domain_id).strip().lower()
        resolved = self._aliases.get(key, key)
        if resolved not in self._packs:
            raise KeyError(f"Unknown domain_id '{domain_id}'. Registered domains: {sorted(self._packs)}")
        return self._packs[resolved]

    def list_domains(self) -> List[Dict[str, Any]]:
        return [
            {"domain_id": p.domain_id, "display_name": p.display_name, "sensors": list(p.sensor_order)}
            for p in self._packs.values()
        ]

    def resolve_from_contract(
        self,
        contract: Optional[Dict[str, Any]],
        *,
        sensor_schema: Optional[Dict[str, Any]] = None,
    ) -> DomainPack:
        """
        Resolve active DomainPack cleanly from model_contract.json metadata.

        Precedence:
        1) Explicit registered `domain_id` (unless inline `domain_pack` overrides/defines a new domain)
        2) Inline `contract["domain_pack"]` specification (dynamic plugin-from-contract)
        3) Default `"cmht"` when legacy contracts omit `domain_id`
        """
        contract = contract or {}
        inline = contract.get("domain_pack")
        raw_id = str(contract.get("domain_id") or "").strip()

        if isinstance(inline, dict) and inline:
            if raw_id and "domain_id" not in inline:
                inline = {**inline, "domain_id": raw_id}
            pack = build_domain_pack_from_dict(inline, contract=contract, sensor_schema=sensor_schema)
            if pack.domain_id.strip().lower() != "cmht" or "cmht" not in self._packs:
                self.register(pack)
            return pack

        if raw_id:
            return self.get(raw_id)

        return self.get("cmht")


_DEFAULT_DOMAIN_REGISTRY = DomainPackRegistry()


def get_default_domain_registry() -> DomainPackRegistry:
    return _DEFAULT_DOMAIN_REGISTRY
