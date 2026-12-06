"""Comprehensive tests for V3 architecture/calibration parity, DB migration, and non-car domain plugins."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
from sqlalchemy import create_engine, inspect, text
import torch

from app import create_app
from app.config import (
    AppSettings,
    AuthSettings,
    DatabaseSettings,
    ProfileBudget,
    ReplaySettings,
    WandbSettings,
)
from app.db.engine import DatabaseEngineManager
from app.db.models import Base, ProvenanceRecord, RecoverySimulationRecord
from infera_core.constants import (
    CALIBRATION_VERSION,
    CLASS_NAMES,
    COUNT_BUCKETS,
    INPUT_SCHEMA_VERSION,
    MODEL_CONTRACT_VERSION,
    PREPROCESS_VERSION,
    SENSOR_ORDER,
)
from infera_core.domains.registry import DomainPackRegistry
from infera_core.enums import DeployProfile, ProvenanceStatus, UncertaintyBand
from infera_core.models import InferaMultiModalNet


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def _app_settings(tmp_path: Path, export_dir: Path, replay_dir: Path, *, model_ref: str = "candidate") -> AppSettings:
    return AppSettings(
        wandb=WandbSettings(
            enabled=False,
            entity="test-entity",
            project="infera",
            artifact_name="infera-model",
            model_ref=model_ref,
            auto_fetch_on_start=False,
            allow_latest=False,
            fallback_enabled=True,
            local_cache_dir=tmp_path / "cache",
            local_artifact_dir=export_dir,
            allowed_refs=("production", "best-validation", "candidate", "staging", "v2-masked-latent", "v3-grandmaster"),
        ),
        auth=AuthSettings(mode="local_dev", rate_limit_per_min=60),
        replay=ReplaySettings(replay_bundle_dir=replay_dir, cors_allowed_origins=("http://localhost:5173",)),
        database=DatabaseSettings(
            url=f"sqlite:///{(tmp_path / 'domain_test.db').as_posix()}",
            fallback_to_sqlite=True,
            fallback_sqlite_path=tmp_path / "domain_fallback.db",
        ),
        budget=ProfileBudget.for_profile(DeployProfile.STANDARD),
    )


def test_legacy_sqlite_schema_migrates_safely_for_arbitrary_domains(tmp_path: Path):
    """Ensure legacy DBs with CHECK constraints on faulty_sensor and missing domain_id upgrade non-destructively."""
    db_file = tmp_path / "legacy.db"
    legacy_url = f"sqlite:///{db_file.as_posix()}"
    eng = create_engine(legacy_url, future=True)
    with eng.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE inference_runs (
                    id VARCHAR(36) PRIMARY KEY,
                    created_at DATETIME NOT NULL,
                    updated_at DATETIME NOT NULL,
                    deleted_at DATETIME,
                    latency_ms FLOAT NOT NULL,
                    run_id VARCHAR(64) NOT NULL UNIQUE,
                    drive_id VARCHAR(128) NOT NULL,
                    sample_id VARCHAR(160) NOT NULL,
                    sample_timestamp FLOAT NOT NULL,
                    model_ref VARCHAR(160) NOT NULL,
                    calibration_ref VARCHAR(96) NOT NULL,
                    decision VARCHAR(16) NOT NULL,
                    abstain_reason TEXT,
                    support_tier VARCHAR(32) NOT NULL,
                    mode VARCHAR(32) NOT NULL,
                    uncertainty_score FLOAT NOT NULL,
                    requested_mask_json TEXT NOT NULL,
                    corruption_preset_json TEXT NOT NULL,
                    scene_state_json TEXT NOT NULL,
                    sensor_status_json TEXT NOT NULL,
                    baseline_snapshot_json TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE run_provenance (
                    id VARCHAR(36) PRIMARY KEY,
                    created_at DATETIME NOT NULL,
                    updated_at DATETIME NOT NULL,
                    run_id VARCHAR(64) NOT NULL,
                    field_name VARCHAR(64) NOT NULL,
                    count_bucket VARCHAR(24) NOT NULL,
                    presence_prob FLOAT,
                    bucket_probs_json TEXT NOT NULL,
                    provenance_status VARCHAR(24) NOT NULL,
                    uncertainty_band VARCHAR(16) NOT NULL,
                    uncertainty_score FLOAT NOT NULL,
                    sources_json TEXT NOT NULL,
                    gate_weights_json TEXT NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE recovery_simulations (
                    id VARCHAR(36) PRIMARY KEY,
                    created_at DATETIME NOT NULL,
                    updated_at DATETIME NOT NULL,
                    latency_ms FLOAT NOT NULL,
                    sim_id VARCHAR(64) NOT NULL UNIQUE,
                    clip_drive_id VARCHAR(128) NOT NULL,
                    faulty_sensor VARCHAR(10) NOT NULL CHECK (faulty_sensor IN ('rgb', 'thermal', 'lidar', 'radar_cmht', 'imu', 'gps')),
                    fault_mode VARCHAR(32) NOT NULL,
                    outage_start INTEGER NOT NULL,
                    outage_end INTEGER NOT NULL,
                    n_steps INTEGER NOT NULL,
                    recovered_steps INTEGER,
                    model_ref VARCHAR(160) NOT NULL,
                    steps_json TEXT NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO recovery_simulations (
                    id, created_at, updated_at, latency_ms,
                    sim_id, clip_drive_id, faulty_sensor, fault_mode,
                    outage_start, outage_end, n_steps,
                    recovered_steps, model_ref, steps_json
                ) VALUES (
                    'uuid-legacy-1', '2026-01-01 00:00:00', '2026-01-01 00:00:00', 12.5,
                    'sim_legacy_1', 'drive_0', 'rgb', 'MISSING',
                    1, 3, 8, 2, 'v1', '[]'
                )
                """
            )
        )
        conn.execute(
            text(
                """
                INSERT INTO inference_runs (
                    id, created_at, updated_at, latency_ms,
                    run_id, drive_id, sample_id, sample_timestamp,
                    model_ref, calibration_ref, decision, abstain_reason,
                    support_tier, mode, uncertainty_score,
                    requested_mask_json, corruption_preset_json, scene_state_json, sensor_status_json
                ) VALUES (
                    'uuid-run-legacy', '2026-01-01 00:00:00', '2026-01-01 00:00:00', 5.0,
                    'run_amr_1', 'aisle_run_0', 'tick_0', 0.0,
                    'v1', 'v1', 'estimate', NULL,
                    'full_core', 'accuracy_first', 0.14,
                    '{}', '{}', '{}', '{}'
                )
                """
            )
        )
    eng.dispose()

    mgr = DatabaseEngineManager(
        DatabaseSettings(url=legacy_url, fallback_to_sqlite=False, fallback_sqlite_path=tmp_path / "unused.db"),
        ProfileBudget.for_profile(DeployProfile.STANDARD),
    )
    mgr.initialize()
    try:
        insp = inspect(mgr._engine)
        inf_cols = {c["name"] for c in insp.get_columns("inference_runs")}
        rec_cols = {c["name"] for c in insp.get_columns("recovery_simulations")}
        assert "domain_id" in inf_cols
        assert "domain_id" in rec_cols

        with mgr.session() as session:
            # Legacy row preserved with cmht domain_id default
            legacy = session.query(RecoverySimulationRecord).filter_by(sim_id="sim_legacy_1").one_or_none()
            assert legacy is not None
            assert legacy.faulty_sensor == "rgb"
            assert legacy.domain_id == "cmht"

            # New non-CMHT sensor ID & wide count_bucket insert without CHECK/length errors
            session.add(
                RecoverySimulationRecord(
                    sim_id="sim_amr_1",
                    domain_id="warehouse_amr",
                    clip_drive_id="aisle_north_1",
                    faulty_sensor="chassis_vibration_long_sensor_name",
                    fault_mode="MISSING",
                    outage_start=1,
                    outage_end=3,
                    n_steps=6,
                    recovered_steps=2,
                    steps_json=[],
                    model_ref="v3-amr",
                    latency_ms=10.0,
                )
            )
            session.add(
                ProvenanceRecord(
                    run_id="run_amr_1",
                    field_name="Worker",
                    count_bucket="critical_high_density_zone_tier",
                    presence_prob=0.91,
                    provenance_status=ProvenanceStatus.INFERRED,
                    uncertainty_band=UncertaintyBand.LOW,
                    uncertainty_score=0.14,
                    sources_json=["cam_front"],
                    bucket_probs_json={"critical_high_density_zone_tier": 0.91},
                    gate_weights_json={"cam_front": 0.65},
                )
            )
    finally:
        mgr.dispose()


def test_v3_grandmaster_checkpoint_parity_logit_bias_abstain_and_hf_mad(tmp_path: Path, dev_bundle_dirs):
    """Verify V3 transformer + ConvNeXt/ResNet-avgconv + Dual-BEV + MAE + logit_bias + HF MAD end-to-end."""
    torch.manual_seed(77)
    export_dir = tmp_path / "v3_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = dev_bundle_dirs["replay_dir"]

    # Clone metadata from CMHT fixture then upgrade to full V3 transformer spec
    base_dir = dev_bundle_dirs["export_dir"]
    for fname in ("model_contract.json", "sensor_schema.json", "normalization.json", "class_mapping.json", "metrics_summary.json", "model_card.md"):
        (export_dir / fname).write_text((base_dir / fname).read_text(encoding="utf-8"), encoding="utf-8")

    # V3 architecture using ConvNeXt/avgconv backbones, Dual-BEV point encoder, transformer fusion & imputation
    # (ConvNeXt falls back cleanly if weights missing when use_pretrained_rgb=False)
    net = InferaMultiModalNet(
        num_classes=len(CLASS_NAMES),
        num_buckets=len(COUNT_BUCKETS),
        emb_dim=64,
        fusion_mode="transformer",
        use_pretrained_rgb=False,
        rgb_backbone="convnext_tiny",
        thermal_backbone="resnet18_avgconv",
        enable_latent_reconstruction=True,
        use_bev_pointnet=True,
        v3_pointnet=True,
        enable_imputation=True,
        use_v3_modal_tokens=True,
        use_v3_transformer=True,
        use_v3_fusion_head=True,
    )
    with torch.no_grad():
        bias_tensor = net.fusion_head[-1].bias.view(len(CLASS_NAMES), len(COUNT_BUCKETS))
        bias_tensor[0].copy_(torch.tensor([-0.9, 2.3, -0.8], dtype=torch.float32))
        bias_tensor[1:].copy_(torch.tensor([1.8, -0.7, -0.9], dtype=torch.float32))
    torch.save({"model_state_dict": net.state_dict()}, export_dir / "model_state.pt")

    model_cfg = {
        "architecture": "InferaMultiModalNet",
        "embedding_dim": 64,
        "fusion_mode": "transformer",
        "rgb_backbone": "convnext_tiny",
        "thermal_backbone": "resnet18_avgconv",
        "enable_latent_reconstruction": True,
        "use_bev_pointnet": True,
        "image_size": 64,
        "lidar_points": 64,
        "radar_points": 32,
        "num_classes": len(CLASS_NAMES),
        "num_buckets": len(COUNT_BUCKETS),
    }
    _write_json(model_cfg, export_dir / "model_config.json")

    health_cfg = json.loads((base_dir / "health_thresholds.json").read_text(encoding="utf-8"))
    health_cfg["max_rgb_hf_mad"] = 8.0
    health_cfg["max_thermal_hf_mad"] = 8.0
    _write_json(health_cfg, export_dir / "health_thresholds.json")

    cal_cfg = json.loads((base_dir / "calibration.json").read_text(encoding="utf-8"))
    cal_cfg["calibration_version"] = CALIBRATION_VERSION
    cal_cfg["temperature"] = 1.15
    cal_cfg["class_logit_bias"] = [[0.2, 1.4, -0.3] for _ in CLASS_NAMES]
    _write_json(cal_cfg, export_dir / "calibration.json")

    contract_files = [
        "model_state.pt", "model_config.json", "model_contract.json",
        "sensor_schema.json", "normalization.json", "health_thresholds.json",
        "calibration.json", "class_mapping.json", "metrics_summary.json", "model_card.md",
    ]
    _write_json(
        {
            "contract_version": MODEL_CONTRACT_VERSION,
            "version_tag": "v3-grandmaster",
            "files": {fn: _sha256(export_dir / fn) for fn in contract_files},
        },
        export_dir / "artifact_manifest.json",
    )

    cfg = _app_settings(tmp_path, export_dir, replay_dir, model_ref="v3-grandmaster")
    app = create_app(settings=cfg)
    client = app.test_client()
    try:
        health = client.get("/api/v1/health").get_json()
        assert health["model_ready"] is True, f"Model failed to load: {health.get('last_error')}"
        assert health["active_model"]["model_ref"].endswith("v3-grandmaster")
        assert health["active_model"]["architecture"] == "InferaMultiModalNet"

        samples = client.get("/api/v1/samples?limit=5").get_json()["samples"]
        sid = samples[0]["sample_id"]

        # 1) Normal pass applies V3 transformer + class_logit_bias cleanly
        clean = client.post(f"/api/v1/inference/{sid}", json={"compare_baseline": False}).get_json()
        assert clean["decision"] == "ESTIMATE"

        # 2) Zero-evidence pass MUST NOT apply class_logit_bias -> strictly uniform 1/3 -> ABSTAIN
        zero = client.post(
            f"/api/v1/inference/{sid}",
            json={"requested_availability_mask": {s: False for s in SENSOR_ORDER}, "compare_baseline": False},
        ).get_json()
        assert zero["decision"] == "ABSTAIN"
        assert zero["uncertainty_score"] == 1.0
        for cname in CLASS_NAMES:
            bprobs = list(zero["scene_state"][cname]["bucket_probs"].values())
            assert all(abs(p - (1.0 / len(COUNT_BUCKETS))) < 1e-2 for p in bprobs)

        # 3) RGB dropout uses V3 learned latent AE reconstruction
        dropped = client.post(
            f"/api/v1/inference/{sid}",
            json={"failure_mask": {"rgb": True}, "compare_baseline": True},
        ).get_json()
        rec_rgb = dropped["reconstruction"]["reconstructed_modalities"]["rgb"]
        assert rec_rgb["reconstruction_mode"] == "learned_cross_modal_mae"
        assert rec_rgb["reconstructed_representation"]["predicted_latent_norm"] > 0.0

        # 4) Severe Gaussian noise triggers V3 high-frequency MAD health check
        noisy = client.post(
            f"/api/v1/inference/{sid}",
            json={"corruption_preset": {"rgb": {"type": "noise", "severity": 3}}, "compare_baseline": False},
        ).get_json()
        assert noisy["sensor_status"]["rgb"]["state"] == "DEGRADED"
        assert "high_freq_noise" in noisy["sensor_status"]["rgb"]["reason"]
    finally:
        app.extensions["infera"].db_manager.dispose()


def test_custom_non_car_domain_pack_end_to_end(tmp_path: Path):
    """Verify full stack works cleanly on an arbitrary 3-sensor warehouse robotics domain without code edits."""
    torch.manual_seed(123)
    rng = np.random.default_rng(123)

    amr_sensors = ["cam_front", "chassis_vib", "wheel_odom"]
    amr_classes = ["Obstacle", "Worker", "Pallet"]
    amr_buckets = ["Low", "Med", "High"]

    inline_domain_pack: Dict[str, Any] = {
        "domain_id": "warehouse_amr",
        "display_name": "Warehouse AMR Safety",
        "description": "Autonomous mobile robot collision & human-proximity safety across front camera, vibration timeseries, and wheel odometry.",
        "core_sensors": ["cam_front", "chassis_vib", "wheel_odom"],
        "class_names": amr_classes,
        "count_buckets": amr_buckets,
        "dataset_profiles": ["amr-warehouse-v1"],
        "terminology": {
            "sequence_label": "Run",
            "sequence_label_plural": "Runs",
            "sample_label": "Tick",
            "sample_label_plural": "Ticks",
            "unit_label": "AMR Unit",
            "monitor_title": "3-Stream AMR Telemetry",
            "entity_label": "aisle hazards",
        },
        "sensors": [
            {
                "sensor_id": "cam_front",
                "display_name": "Front Optical Cam",
                "short_label": "FrontCam",
                "handler_type": "image_2d",
                "viewer_type": "image_2d",
                "tensor_key": "cam_front",
                "is_core": True,
                "default_shape": [3, 64, 64],
                "norm_keys": ["cam_front_mean", "cam_front_std"],
                "channels": ["R", "G", "B"],
                "corruption_presets": ["blur", "occlusion", "noise"],
                "unit_cost_usd": 140.0,
                "power_w": 2.5,
            },
            {
                "sensor_id": "chassis_vib",
                "display_name": "Chassis Vibration 1D",
                "short_label": "Vib1D",
                "handler_type": "timeseries_1d",
                "viewer_type": "timeseries_1d",
                "tensor_key": "chassis_vib_seq",
                "is_core": True,
                "default_shape": [24, 3],
                "norm_keys": ["chassis_vib_scale"],
                "channels": ["vx", "vy", "vz"],
                "corruption_presets": ["frozen", "noise"],
                "unit_cost_usd": 80.0,
                "power_w": 0.6,
            },
            {
                "sensor_id": "wheel_odom",
                "display_name": "Wheel Odometry Bus",
                "short_label": "WheelOdom",
                "handler_type": "vector_telemetry",
                "viewer_type": "vector_telemetry",
                "tensor_key": "wheel_odom_vec",
                "is_core": True,
                "default_shape": [4],
                "norm_keys": ["wheel_odom_scale"],
                "channels": ["v_mps", "omega_rps", "slip", "batt_pct"],
                "corruption_presets": ["jitter", "jump"],
                "config": {"kinematic_gps": False, "max_step_delta": 25.0},
                "unit_cost_usd": 200.0,
                "power_w": 1.2,
            },
        ],
        "cross_modal_coupling": {
            "cam_front": {"chassis_vib": 0.65, "wheel_odom": 0.55},
            "chassis_vib": {"cam_front": 0.70, "wheel_odom": 0.75},
            "wheel_odom": {"chassis_vib": 0.80, "cam_front": 0.60},
        },
        "fallback_health_cfg": {
            "max_age_ms": {s: 150.0 for s in amr_sensors},
            "degraded_enter_quality": 0.45,
            "degraded_exit_quality": 0.60,
            "degraded_enter_windows_N": 3,
            "recovery_valid_samples_K": 4,
            "min_finite_fraction": 0.85,
            "min_image_std": 2.0,
            "min_laplacian_var": 8.0,
        },
    }

    reg = DomainPackRegistry()
    contract = {
        "contract_version": MODEL_CONTRACT_VERSION,
        "input_schema_version": "warehouse_amr-schema-v1",
        "preprocess_version": PREPROCESS_VERSION,
        "calibration_version": CALIBRATION_VERSION,
        "domain_id": "warehouse_amr",
        "domain_pack": inline_domain_pack,
        "dataset_profiles": ["amr-warehouse-v1"],
        "sensor_order": amr_sensors,
        "class_names": amr_classes,
        "count_buckets": amr_buckets,
    }
    pack = reg.resolve_from_contract(contract)

    export_dir = tmp_path / "amr_export"
    replay_dir = tmp_path / "amr_replay"
    samples_dir = replay_dir / "samples"
    eval_dir = replay_dir / "evaluation"
    export_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    net = InferaMultiModalNet(
        num_classes=len(amr_classes),
        num_buckets=len(amr_buckets),
        emb_dim=48,
        fusion_mode="gated",
        use_pretrained_rgb=False,
        rgb_backbone="compact_cnn",
        enable_latent_reconstruction=True,
        sensor_specs=pack.encoder_sensor_configs(),
    )
    with torch.no_grad():
        b = net.fusion_head[-1].bias.view(len(amr_classes), len(amr_buckets))
        b.zero_()
        b[:, 2].copy_(torch.tensor([2.4, 2.0, 1.8], dtype=torch.float32))
    torch.save(net.state_dict(), export_dir / "model_state.pt")

    _write_json(
        {
            "architecture": "InferaMultiModalNet",
            "embedding_dim": 48,
            "fusion_mode": "gated",
            "rgb_backbone": "compact_cnn",
            "enable_latent_reconstruction": True,
            "image_size": 64,
            "num_classes": len(amr_classes),
            "num_buckets": len(amr_buckets),
        },
        export_dir / "model_config.json",
    )
    _write_json(contract, export_dir / "model_contract.json")
    _write_json(
        {"amr-warehouse-v1": {"cam_front": {"shape": [3, 64, 64]}, "chassis_vib": {"shape": [24, 3]}, "wheel_odom": {"shape": [4]}}},
        export_dir / "sensor_schema.json",
    )
    _write_json(
        {
            "preprocess_version": PREPROCESS_VERSION,
            "cam_front_mean": [0.485, 0.456, 0.406],
            "cam_front_std": [0.229, 0.224, 0.225],
            "chassis_vib_scale": [2.0, 2.0, 2.0],
            "wheel_odom_scale": [5.0, 3.0, 1.0, 100.0],
        },
        export_dir / "normalization.json",
    )
    _write_json(inline_domain_pack["fallback_health_cfg"], export_dir / "health_thresholds.json")
    _write_json(
        {
            "calibration_version": CALIBRATION_VERSION,
            "temperature": 1.0,
            "abstain_uncertainty_threshold": 0.92,
            "min_eligible_quality": 0.10,
            "uncalibrated_calib": {"nll": 0.55, "brier": 0.30, "ece": 0.10},
            "calibrated_calib": {"nll": 0.48, "brier": 0.26, "ece": 0.05},
            "risk_coverage_curve": [{"uncertainty_threshold": 0.92, "coverage": 0.96, "selective_bucket_acc": 0.88}],
            "group_metrics": {"all_core": {"status": "EVALUATED", "n_samples": 8, "ece": 0.05, "macro_f1_supported": 0.84}},
        },
        export_dir / "calibration.json",
    )
    _write_json({"idx_to_class": amr_classes, "idx_to_bucket": amr_buckets}, export_dir / "class_mapping.json")
    metrics_summary = {
        "n_samples": 8,
        "macro_f1_supported_classes": 0.84,
        "mean_bucket_acc": 0.88,
        "ece": 0.05,
        "nll": 0.48,
        "brier": 0.26,
        "abstain_rate": 0.05,
        "coverage": 0.95,
        "eval_split_used": "test",
    }
    _write_json(metrics_summary, export_dir / "metrics_summary.json")
    (export_dir / "model_card.md").write_text("# Warehouse AMR Safety Pack\n", encoding="utf-8")

    files_to_hash = [
        "model_state.pt", "model_config.json", "model_contract.json",
        "sensor_schema.json", "normalization.json", "health_thresholds.json",
        "calibration.json", "class_mapping.json", "metrics_summary.json", "model_card.md",
    ]
    _write_json(
        {"contract_version": MODEL_CONTRACT_VERSION, "version_tag": "amr-v1", "files": {fn: _sha256(export_dir / fn) for fn in files_to_hash}},
        export_dir / "artifact_manifest.json",
    )

    rep_entries = []
    for i in range(8):
        sid = f"aisle_run_0_tick_{i:03d}"
        cam = rng.integers(30, 230, size=(3, 64, 64), dtype=np.uint8)
        cam[:, 10:50, 12:52] = np.clip(cam[:, 10:50, 12:52].astype(np.int32) + 25, 0, 255).astype(np.uint8)
        vib = np.stack([np.array([0.5 * math.sin(0.5 * k + i), 0.3 * math.cos(0.4 * k), 0.1 * k], dtype=np.float32) for k in range(24)], axis=0)
        odom = np.array([1.2 + 0.1 * i, 0.05, 0.02, 84.0 - i], dtype=np.float32)
        np.savez_compressed(samples_dir / f"{sid}.npz", cam_front=cam, chassis_vib_seq=vib, wheel_odom_vec=odom)
        rep_entries.append(
            {
                "sample_id": sid,
                "drive_id": "aisle_run_0",
                "anchor_timestamp": 1700100000.0 + i * 0.2,
                "split": "test",
                "is_recovery_clip": True,
                "sensor_sync": {s: {"grade": "EXACT", "delta_ms": 5.0, "eligible": True} for s in amr_sensors},
                "ground_truth": {"Obstacle": "Low", "Worker": "High", "Pallet": "Med"},
                "file": f"samples/{sid}.npz",
            }
        )

    _write_json(metrics_summary, eval_dir / "metrics.json")
    _write_json({"temperature": 1.0, "abstain_uncertainty_threshold": 0.92, "calibrated_calib": {"ece": 0.05}}, eval_dir / "calibration.json")
    (eval_dir / "per_mask_metrics.csv").write_text(
        "mask_name,support_tier,n_samples,macro_f1,mean_bucket_acc,ece,abstain_rate\n"
        "all_core,full_core,8,0.84,0.88,0.05,0.02\n"
        "cam_front_missing,partial_core,8,0.72,0.79,0.09,0.12\n",
        encoding="utf-8",
    )
    _write_json(
        {"contract_version": MODEL_CONTRACT_VERSION, "domain_id": "warehouse_amr", "domain_pack": inline_domain_pack, "samples": rep_entries},
        replay_dir / "replay_index.json",
    )

    cfg = _app_settings(tmp_path, export_dir, replay_dir, model_ref="candidate")
    app = create_app(settings=cfg)
    client = app.test_client()
    try:
        # 1) Datasets & Presets serve dynamic non-CMHT taxonomy
        ds = client.get("/api/v1/datasets").get_json()
        assert ds["domain_id"] == "warehouse_amr"
        assert ds["supported_modalities"] == amr_sensors
        assert ds["class_names"] == amr_classes
        assert ds["count_buckets"] == amr_buckets
        assert ds["domain_pack"]["terminology"]["sequence_label"] == "Run"

        pr = client.get("/api/v1/presets").get_json()
        assert pr["domain_id"] == "warehouse_amr"
        assert pr["sensor_order"] == amr_sensors

        sid0 = rep_entries[0]["sample_id"]
        # 2) ModalityHandler preview endpoints (image_2d PNG, timeseries_1d JSON, vector_telemetry JSON)
        p_cam = client.get(f"/api/v1/samples/{sid0}/preview/cam_front")
        assert p_cam.status_code == 200 and p_cam.mimetype == "image/png"

        p_vib = client.get(f"/api/v1/samples/{sid0}/preview/chassis_vib").get_json()
        assert p_vib["viewer_kind"] == "timeseries_1d"
        assert p_vib["channels"] == ["vx", "vy", "vz"]
        assert p_vib["steps"] == 24

        p_odom = client.get(f"/api/v1/samples/{sid0}/preview/wheel_odom").get_json()
        assert p_odom["viewer_kind"] == "scalar_vector"
        assert len(p_odom["vector"]) == 4

        # 3) Clean & Faulted inference + MAE reconstruction + Provenance + ABSTAIN
        clean_res = client.post(f"/api/v1/inference/{sid0}", json={"compare_baseline": False}).get_json()
        assert clean_res["domain_id"] == "warehouse_amr"
        assert clean_res["decision"] == "ESTIMATE"
        assert set(clean_res["scene_state"].keys()) == set(amr_classes)
        assert clean_res["scene_state"]["Worker"]["count_bucket"] in amr_buckets

        fault_res = client.post(
            f"/api/v1/inference/{sid0}",
            json={"failure_mask": {"cam_front": True}, "compare_baseline": True},
        ).get_json()
        rec_cam = fault_res["reconstruction"]["reconstructed_modalities"]["cam_front"]
        assert rec_cam["reconstructable"] is True
        assert set(rec_cam["contributor_weights"].keys()) <= {"chassis_vib", "wheel_odom"}

        abstain_res = client.post(
            f"/api/v1/inference/{sid0}",
            json={"requested_availability_mask": {s: False for s in amr_sensors}, "compare_baseline": False},
        ).get_json()
        assert abstain_res["decision"] == "ABSTAIN"
        assert abstain_res["uncertainty_score"] == 1.0

        # 4) Recovery clip hysteresis simulation on timeseries sensor chassis_vib
        rec_sim = client.post(
            "/api/v1/recovery/simulate",
            json={"faulty_sensor": "chassis_vib", "fault_mode": "MISSING", "outage_start": 1, "outage_end": 3, "max_steps": 6},
        ).get_json()
        assert rec_sim["domain_id"] == "warehouse_amr"
        assert rec_sim["faulty_sensor"] == "chassis_vib"
        assert any(s["faulty_sensor_state"] == "RECOVERING" for s in rec_sim["steps"])

        # 5) Evaluation BOM & ReportLab PDF generation for arbitrary 3-sensor domain
        ev_res = client.get("/api/v1/evaluation").get_json()
        assert ev_res["subset_frontier"]["sensor_order"] == amr_sensors
        assert ev_res["subset_frontier"]["default_sensor_unit_assumption"]["chassis_vib"]["cost_usd"] == 80.0

        pdf_resp = client.get(f"/api/v1/report/pdf?run_id={fault_res['run_id']}&sim_id={rec_sim['sim_id']}")
        assert pdf_resp.status_code == 200
        assert pdf_resp.mimetype == "application/pdf"
        assert pdf_resp.data.startswith(b"%PDF-")
    finally:
        app.extensions["infera"].db_manager.dispose()


def test_evaluation_service_v3_bitstring_preservation_and_derived_stress_reports(tmp_path: Path, dev_bundle_dirs):
    """Ensure EvaluationService preserves leading-zero mask_bits and derives V3 counterfactual & stress summaries."""
    from app.services.evaluation_service import EvaluationService
    from app.services.model_manager import ModelManager

    replay_dir = tmp_path / "replay_v3"
    eval_dir = replay_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (replay_dir / "replay_index.json").write_text(json.dumps({"samples": []}), encoding="utf-8")

    (eval_dir / "per_mask_metrics.csv").write_text(
        "mask_bits,mask_name,n_samples,macro_f1_supported,mean_bucket_acc,ece,abstain_rate\n"
        "001000,lidar,647,0.4933,0.7396,0.0641,0.0046\n"
        "100000,rgb,647,0.4216,0.7457,0.0717,0.0\n"
        "110000,rgb+thermal,647,0.4117,0.7548,0.1211,0.0\n"
        "111000,rgb+thermal+lidar,647,0.3998,0.7517,0.1153,0.0\n",
        encoding="utf-8",
    )
    (eval_dir / "all_63_mask_stress_matrix.csv").write_text(
        "eval_split,mask_code,sensors_active,num_active,n_samples,macro_f1,nll,gate_rgb,gate_thermal,gate_lidar,gate_radar_cmht,gate_imu,gate_gps\n"
        "exact6_test,111111,all,6,724,0.9895,0.3345,0.3018,0.3524,0.0937,0.2060,0.0265,0.0195\n"
        "exact6_test,011111,no_rgb,5,724,0.9839,0.3508,0.0,0.5,0.2,0.2,0.05,0.05\n"
        "exact6_test,101111,no_th,5,724,0.9767,0.3533,0.5,0.0,0.2,0.2,0.05,0.05\n",
        encoding="utf-8",
    )
    (eval_dir / "corruption_stress_sweep.csv").write_text(
        "eval_split,sensor,corruption,severity,macro_f1\n"
        "core3_test,clean_baseline,none,0,0.3998\n"
        "core3_test,rgb,blur,1,0.4445\n",
        encoding="utf-8",
    )
    (eval_dir / "sensor_health_eval.json").write_text(
        json.dumps(
            {
                "configured_recovery_valid_samples_K": 5,
                "false_alarm_rate": 0.0,
                "fn": 0,
                "tp": 42,
                "precision": 1.0,
                "recall": 1.0,
                "measured_time_to_recover_steps": {"degraded_thermal": 5, "missing_rgb": 5},
            }
        ),
        encoding="utf-8",
    )
    (eval_dir / "reconstruction_eval.json").write_text(
        json.dumps({"mean_masked_latent_cosine": 0.7244, "exact6_within_drive": {"mean_masked_latent_cosine": 0.7669}}),
        encoding="utf-8",
    )

    cfg = _app_settings(tmp_path, dev_bundle_dirs["export_dir"], replay_dir)
    from app.providers.local_provider import LocalArtifactProvider

    prov = LocalArtifactProvider(dev_bundle_dirs["export_dir"], allow_latest=False, default_ref="candidate")
    mgr = ModelManager(settings=cfg, primary_provider=prov, fallback_provider=prov)
    mgr.initialize()
    svc = EvaluationService(replay_dir, mgr)
    summary = svc.get_summary_bundle()

    subsets = summary["subset_frontier"]["subsets"]
    assert subsets[0]["mask_bits"] == "001000"
    assert subsets[0]["bom_mode"] == "exact"
    assert subsets[0]["macro_f1"] == pytest.approx(0.4933)
    assert summary["slices"]["per_mask_metrics"][0]["mask_bits"] == "001000"

    cf = summary["stress_tests"]["counterfactual_utility"]
    assert cf["status"] == "EVALUATED"
    assert cf["modalities"]["rgb"]["val_macro_f1_without"] == pytest.approx(0.9839)
    assert cf["modalities"]["thermal"]["mean_delta_nll"] == pytest.approx(0.0188, abs=1e-4)

    st = summary["stress_tests"]["validation_stress_tests"]
    assert st["all_faults_detected"] is True
    assert st["exhaustive_63_masks_count"] == 3
    assert st["corruption_sweeps_count"] == 1
    assert st["masked_latent_cosine"] == pytest.approx(0.7244)


def test_pulled_local_v3_catalog_and_replay_bundle_end_to_end(tmp_path: Path):
    """If local pulled W&B V3 catalog + replay_bundle exist, verify full boot, eval, inference, recovery, and PDF."""
    backend_root = Path(__file__).resolve().parents[1]
    catalog_dir = backend_root / "local_artifacts" / "catalog"
    replay_dir = backend_root / "local_artifacts" / "replay_bundle"
    if not (catalog_dir / "versions" / "v3-grandmaster" / "artifact_manifest.json").exists():
        pytest.skip("Pulled W&B V3 catalog not present on disk.")

    cfg = _app_settings(tmp_path, catalog_dir, replay_dir, model_ref="v3-grandmaster")
    app = create_app(settings=cfg, auto_init_model=True)
    client = app.test_client()
    try:
        health = client.get("/api/v1/health").get_json()
        assert health["model_ready"] is True
        assert health["active_model"]["model_ref"] == "infera-model:v3-grandmaster"

        models = client.get("/api/v1/models").get_json()
        refs = {m["reference"] for m in models["models"]}
        assert {"v3-grandmaster", "v2-masked-latent"} <= refs

        v3_metrics = json.loads((catalog_dir / "versions" / "v3-grandmaster" / "metrics_summary.json").read_text(encoding="utf-8"))
        ev = client.get("/api/v1/evaluation").get_json()
        assert ev["metrics"]["macro_f1_supported_classes"] == pytest.approx(float(v3_metrics["macro_f1_supported_classes"]))
        assert ev["subset_frontier"]["subsets"][0]["mask_bits"] == "001000"
        assert ev["stress_tests"]["counterfactual_utility"]["status"] == "EVALUATED"

        samples = client.get("/api/v1/samples?limit=2").get_json()["samples"]
        sid = samples[0]["sample_id"]
        inf = client.post(f"/api/v1/inference/{sid}", json={"failure_mask": {"rgb": True}, "compare_baseline": True})
        assert inf.status_code == 200
        inf_data = inf.get_json()
        assert inf_data["model_ref"] == "infera-model:v3-grandmaster"
        uq = inf_data["uncertainty_decomposition"]
        if uq.get("ensemble_members", 1) > 1:
            assert uq["mode"] == "ensemble_bald"
            assert 0.0 <= float(uq["epistemic_uncertainty"]) <= float(uq["total_uncertainty"])
            assert 0.0 <= float(uq["aleatoric_uncertainty"]) <= float(uq["total_uncertainty"])

        rec = client.post(
            "/api/v1/recovery/simulate",
            json={"faulty_sensor": "rgb", "fault_mode": "MISSING", "outage_start": 1, "outage_end": 4, "max_steps": 12},
        )
        assert rec.status_code == 200
        assert rec.get_json()["recovered_steps"] == 5

        pdf = client.get(f"/api/v1/report/pdf?run_id={inf_data['run_id']}&sim_id={rec.get_json()['sim_id']}")
        assert pdf.status_code == 200 and pdf.data.startswith(b"%PDF-")

        cmp_resp = client.post(
            "/api/v1/models/compare",
            json={"sample_id": sid, "challenger_ref": "v2-masked-latent", "failure_mask": {"rgb": True}},
        )
        assert cmp_resp.status_code == 200
        cmp_data = cmp_resp.get_json()
        assert cmp_data["active"]["model_ref"] == "infera-model:v3-grandmaster"
        assert cmp_data["challenger"]["model_ref"] == "infera-model:v2-masked-latent"
        assert "_latent_preds" not in cmp_data["active"]

        ds_data = client.get("/api/v1/datasets").get_json()
        assert ds_data["health_thresholds"]["recovery_valid_samples_K"] == 5
        assert ds_data["model_config"]["image_size"] == 224
        schema_json = json.dumps(ds_data["sensor_schema"])
        assert '"dir"' not in schema_json and "/kaggle/" not in schema_json
    finally:
        app.extensions["infera"].db_manager.dispose()
