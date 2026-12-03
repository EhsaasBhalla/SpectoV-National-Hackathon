"""Shard loading and post-health normalization helpers matching notebook Section 06 & 14."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import numpy as np
import torch

from infera_core.constants import SENSOR_ORDER, SYNC_ELIGIBILITY_WEIGHT


def load_shard_tensors(shard_path: Path) -> Dict[str, np.ndarray]:
    """Load an exported replay .npz shard and convert uint8 images to float32 [0, 1]."""
    if not shard_path.exists():
        raise FileNotFoundError(f"Missing sample shard: {shard_path}")
    with np.load(shard_path) as npz:
        tensors = {k: npz[k].copy() for k in npz.files}
    if tensors["rgb"].dtype == np.uint8:
        tensors["rgb"] = tensors["rgb"].astype(np.float32) / 255.0
    if tensors["thermal"].dtype == np.uint8:
        tensors["thermal"] = tensors["thermal"].astype(np.float32) / 255.0
    return tensors


def prepare_model_batch(
    raw_tensors: Dict[str, np.ndarray],
    health_info: Dict[str, Dict[str, Any]],
    norm_stats: Dict[str, Any],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Normalize tensors and pack single-sample batch dicts for model execution."""
    rgb_mean = np.array(norm_stats["rgb_mean"], dtype=np.float32)[:, None, None]
    rgb_std = np.array(norm_stats["rgb_std"], dtype=np.float32)[:, None, None]
    rgb_norm = (raw_tensors["rgb"] - rgb_mean) / rgb_std
    th_norm = (raw_tensors["thermal"] - float(norm_stats["thermal_mean"])) / float(norm_stats["thermal_std"])
    lidar_pts = raw_tensors["lidar_pts"] / np.array(norm_stats["lidar_scale"], dtype=np.float32)
    radar_pts = raw_tensors["radar_pts"] / np.array(norm_stats["radar_scale"], dtype=np.float32)

    avail_vec = [1.0 if health_info[s]["available"] else 0.0 for s in SENSOR_ORDER]
    sync_vec = [
        SYNC_ELIGIBILITY_WEIGHT.get(str(health_info[s]["synchrony_grade"]).upper(), 0.0)
        * (1.0 if health_info[s]["available"] else 0.0)
        for s in SENSOR_ORDER
    ]
    qual_vec = [float(health_info[s]["quality"]) for s in SENSOR_ORDER]
    delta_vec = [min((health_info[s]["delta_ms"] or 0.0) / 100.0, 5.0) for s in SENSOR_ORDER]
    health_mat = np.stack([health_info[s]["health_feats"] for s in SENSOR_ORDER], axis=0)

    return {
        "rgb": torch.from_numpy(rgb_norm[None]).float().to(device),
        "thermal": torch.from_numpy(th_norm[None]).float().to(device),
        "lidar_pts": torch.from_numpy(lidar_pts[None]).float().to(device),
        "lidar_mask": torch.from_numpy(raw_tensors["lidar_mask"][None]).float().to(device),
        "radar_pts": torch.from_numpy(radar_pts[None]).float().to(device),
        "radar_mask": torch.from_numpy(raw_tensors["radar_mask"][None]).float().to(device),
        "imu_seq": torch.from_numpy(raw_tensors["imu_seq"][None]).float().to(device),
        "gps_vec": torch.from_numpy(raw_tensors["gps_vec"][None]).float().to(device),
        "avail_mask": torch.tensor([avail_vec], dtype=torch.float32, device=device),
        "sync_elig": torch.tensor([sync_vec], dtype=torch.float32, device=device),
        "quality": torch.tensor([qual_vec], dtype=torch.float32, device=device),
        "delta_t": torch.tensor([delta_vec], dtype=torch.float32, device=device),
        "health_feats": torch.from_numpy(health_mat[None]).float().to(device),
    }
