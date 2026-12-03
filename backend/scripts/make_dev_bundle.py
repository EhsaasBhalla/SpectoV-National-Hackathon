"""Generate a complete contract-valid local model_export + replay_bundle fixture for dev/testing."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List
import sys

import numpy as np
import torch

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from infera_core.constants import (
    CALIBRATION_VERSION,
    CHALLENGE_LABEL,
    CLASS_NAMES,
    COUNT_BUCKETS,
    INPUT_SCHEMA_VERSION,
    MODEL_CONTRACT_VERSION,
    PREPROCESS_VERSION,
    PROJECT_NAME,
    SENSOR_ORDER,
    TAGLINE,
)
from infera_core.models import InferaEnsembleWrapper, InferaMultiModalNet


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def build_dev_bundle(
    output_root: Path,
    version_tag: str = "v1-dev",
    ensemble: bool = False,
    seed: int = 42,
    supported_profiles: List[str] | None = None,
) -> Dict[str, Path]:
    """Create a complete 11-file model_export/ and held-out replay_bundle/ under output_root."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    export_dir = output_root / "model_export"
    replay_dir = output_root / "replay_bundle"
    samples_dir = replay_dir / "samples"
    eval_dir = replay_dir / "evaluation"
    export_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    profiles = supported_profiles or ["cmht-core3", "cmht-exact6"]
    img_sz = 64
    n_pts = 64

    if ensemble:
        m1 = InferaMultiModalNet(emb_dim=64, fusion_mode="gated", use_pretrained_rgb=False, rgb_backbone="compact_cnn", thermal_backbone="compact_cnn")
        m2 = InferaMultiModalNet(emb_dim=64, fusion_mode="attention", use_pretrained_rgb=False, rgb_backbone="mini_resnet", thermal_backbone="mini_resnet_1ch")
        torch.save({"m1": m1.state_dict(), "m2": m2.state_dict()}, export_dir / "model_state.pt")
        model_cfg: Dict[str, Any] = {
            "architecture": "InferaEnsembleWrapper",
            "ensemble_strategy": "metric_optimized_ensemble",
            "members": [
                {"name": "m1", "weight": 0.6, "embedding_dim": 64, "fusion_mode": "gated", "rgb_backbone": "compact_cnn", "thermal_backbone": "compact_cnn"},
                {"name": "m2", "weight": 0.4, "embedding_dim": 64, "fusion_mode": "attention", "rgb_backbone": "mini_resnet", "thermal_backbone": "mini_resnet_1ch"},
            ],
            "image_size": img_sz,
            "lidar_points": n_pts,
            "radar_points": 32,
            "num_classes": len(CLASS_NAMES),
            "num_buckets": len(COUNT_BUCKETS),
        }
    else:
        net = InferaMultiModalNet(emb_dim=64, fusion_mode="gated", use_pretrained_rgb=False, rgb_backbone="compact_cnn", thermal_backbone="compact_cnn")
        torch.save(net.state_dict(), export_dir / "model_state.pt")
        model_cfg = {
            "architecture": "InferaMultiModalNet",
            "fusion_mode": "gated",
            "rgb_backbone": "compact_cnn",
            "thermal_backbone": "compact_cnn",
            "embedding_dim": 64,
            "image_size": img_sz,
            "lidar_points": n_pts,
            "radar_points": 32,
            "num_classes": len(CLASS_NAMES),
            "num_buckets": len(COUNT_BUCKETS),
        }

    model_contract = {
        "contract_version": MODEL_CONTRACT_VERSION,
        "project": PROJECT_NAME,
        "challenge": CHALLENGE_LABEL,
        "task": "scene_state_count_bucket",
        "dataset_profiles": profiles,
        "sensor_order": SENSOR_ORDER,
        "input_schema_version": INPUT_SCHEMA_VERSION,
        "class_names": CLASS_NAMES,
        "count_buckets": COUNT_BUCKETS,
        "presence_derivation": "1 - P(bucket == '0')",
        "preprocess_version": PREPROCESS_VERSION,
        "calibration_version": CALIBRATION_VERSION,
    }
    sensor_schema = {
        "drive_dusk_clear_0": {"rgb": {"shape": [3, img_sz, img_sz]}, "thermal": {"shape": [1, img_sz, img_sz]}},
        "drive_night_rain_2": {"rgb": {"shape": [3, img_sz, img_sz]}, "thermal": {"shape": [1, img_sz, img_sz]}},
    }
    normalization = {
        "preprocess_version": PREPROCESS_VERSION,
        "rgb_mean": [0.485, 0.456, 0.406],
        "rgb_std": [0.229, 0.224, 0.225],
        "thermal_mean": 0.5,
        "thermal_std": 0.25,
        "lidar_scale": [50.0, 50.0, 5.0, 255.0],
        "radar_scale": [50.0, 50.0, 5.0, 30.0],
    }
    health_thresholds = {
        "schema_version": "health-v1",
        "max_age_ms": {s: 150.0 for s in SENSOR_ORDER},
        "degraded_enter_quality": 0.45,
        "degraded_exit_quality": 0.60,
        "degraded_enter_windows_N": 3,
        "recovery_valid_samples_K": 4,
        "healthy_validation_windows": 2,
        "min_finite_fraction": 0.85,
        "min_point_count_ratio": 0.15,
        "min_image_std": 2.0,
        "min_laplacian_var": 8.0,
    }
    calibration = {
        "calibration_version": CALIBRATION_VERSION,
        "method": "temperature_scaling",
        "calibration_split_used": "core3_split==calib",
        "temperature": 1.0,
        "abstain_uncertainty_threshold": 0.92,
        "min_eligible_quality": 0.10,
        "uncalibrated_calib": {"nll": 0.82, "brier": 0.41, "ece": 0.19},
        "calibrated_calib": {"nll": 0.71, "brier": 0.35, "ece": 0.08},
        "risk_coverage_curve": [
            {"uncertainty_threshold": 0.75, "coverage": 0.82, "selective_bucket_acc": 0.86},
            {"uncertainty_threshold": 0.92, "coverage": 0.95, "selective_bucket_acc": 0.81},
        ],
        "group_metrics": {
            "all_core": {"status": "EVALUATED", "n_samples": 12, "ece": 0.08, "macro_f1_supported": 0.78},
            "one_core_missing": {"status": "EVALUATED", "n_samples": 12, "ece": 0.11, "macro_f1_supported": 0.69},
            "two_core_missing": {"status": "EVALUATED", "n_samples": 12, "ece": 0.14, "macro_f1_supported": 0.56},
            "exact_six": {"status": "EVALUATED", "n_samples": 6, "ece": 0.07, "macro_f1_supported": 0.81},
        },
    }
    class_mapping = {"idx_to_class": CLASS_NAMES, "idx_to_bucket": COUNT_BUCKETS}
    metrics_summary = {
        "n_samples": 12,
        "macro_f1_supported_classes": 0.74,
        "mean_bucket_acc": 0.82,
        "ece": 0.08,
        "nll": 0.69,
        "brier": 0.34,
        "abstain_rate": 0.08,
        "coverage": 0.92,
        "selective_bucket_acc_on_estimate": 0.85,
        "selective_macro_f1_on_estimate": 0.78,
        "eval_split_used": "test",
        "version_tag": version_tag,
    }
    model_card = f"# INFERA Dev Fixture ({version_tag})\n\n- Challenge: {CHALLENGE_LABEL}\n- Tagline: {TAGLINE}\n"

    write_json(model_cfg, export_dir / "model_config.json")
    write_json(model_contract, export_dir / "model_contract.json")
    write_json(sensor_schema, export_dir / "sensor_schema.json")
    write_json(normalization, export_dir / "normalization.json")
    write_json(health_thresholds, export_dir / "health_thresholds.json")
    write_json(calibration, export_dir / "calibration.json")
    write_json(class_mapping, export_dir / "class_mapping.json")
    write_json(metrics_summary, export_dir / "metrics_summary.json")
    (export_dir / "model_card.md").write_text(model_card, encoding="utf-8")

    contract_files = [
        "model_state.pt", "model_config.json", "model_contract.json",
        "sensor_schema.json", "normalization.json", "health_thresholds.json",
        "calibration.json", "class_mapping.json", "metrics_summary.json", "model_card.md",
    ]
    manifest = {
        "contract_version": MODEL_CONTRACT_VERSION,
        "version_tag": version_tag,
        "files": {fn: sha256_file(export_dir / fn) for fn in contract_files},
    }
    write_json(manifest, export_dir / "artifact_manifest.json")

    rep_entries = []
    for drv, is_e6 in [("drive_dusk_clear_0", True), ("drive_night_rain_2", False)]:
        for i in range(6):
            sid = f"{drv}_test_{i:04d}"
            rgb = rng.integers(35, 220, size=(3, img_sz, img_sz), dtype=np.uint8)
            rgb[:, 12:44, 18:46] = np.clip(rgb[:, 12:44, 18:46].astype(np.int32) + 35, 0, 255).astype(np.uint8)
            th = rng.integers(45, 205, size=(1, img_sz, img_sz), dtype=np.uint8)
            th[:, 16:40, 20:42] = np.clip(th[:, 16:40, 20:42].astype(np.int32) + 35, 0, 255).astype(np.uint8)
            lidar_pts = rng.normal(0.0, 8.0, size=(n_pts, 4)).astype(np.float32)
            lidar_mask = np.ones((n_pts,), dtype=np.float32)
            radar_pts = rng.normal(0.0, 10.0, size=(32, 4)).astype(np.float32) if is_e6 else np.zeros((32, 4), np.float32)
            radar_mask = np.ones((32,), dtype=np.float32) if is_e6 else np.zeros((32,), np.float32)
            imu_seq = np.stack([
                np.array([0.2 * math.sin(0.4 * k + i), 0.1 * math.cos(0.3 * k), 9.81, 0.02 * k, -0.01 * k, 0.03 * k], dtype=np.float32)
                for k in range(16)
            ], axis=0)
            gps_vec = np.array([0.5 + 0.1 * i, 0.2, 6.5, 0.15], dtype=np.float32)

            np.savez_compressed(
                samples_dir / f"{sid}.npz",
                rgb=rgb, thermal=th,
                lidar_pts=lidar_pts, lidar_mask=lidar_mask,
                radar_pts=radar_pts, radar_mask=radar_mask,
                imu_seq=imu_seq, gps_vec=gps_vec,
            )
            sync_info = {}
            for s in SENSOR_ORDER:
                if s in ("rgb", "thermal", "lidar"):
                    sync_info[s] = {"grade": "EXACT", "delta_ms": 4.0, "eligible": True}
                elif is_e6:
                    sync_info[s] = {"grade": "EXACT", "delta_ms": 6.0, "eligible": True}
                else:
                    sync_info[s] = {"grade": "MISSING" if s == "radar_cmht" else "APPROXIMATE", "delta_ms": None if s == "radar_cmht" else 85.0, "eligible": False}
            rep_entries.append({
                "sample_id": sid,
                "drive_id": drv,
                "anchor_timestamp": 1700000000.0 + i * 0.1,
                "split": "test",
                "is_recovery_clip": drv == "drive_night_rain_2",
                "sensor_sync": sync_info,
                "ground_truth": {c: ("1" if c == "Car" else "0") for c in CLASS_NAMES},
                "file": f"samples/{sid}.npz",
            })

    write_json(metrics_summary, eval_dir / "metrics.json")
    write_json({"contract_version": MODEL_CONTRACT_VERSION, "image_dtype": "uint8_0_255", "normalization_applied": False, "samples": rep_entries}, replay_dir / "replay_index.json")
    return {"export_dir": export_dir, "replay_dir": replay_dir}


if __name__ == "__main__":
    target = BACKEND_ROOT / "local_artifacts"
    res = build_dev_bundle(target)
    print(f"Created dev bundle under {target}: {res}")
