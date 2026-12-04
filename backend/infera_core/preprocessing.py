"""Shard loading and resilient post-health normalization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from infera_core.constants import SENSOR_ORDER, SYNC_ELIGIBILITY_WEIGHT


def _coerce_image_tensor(arr: Optional[np.ndarray], channels: int, default_size: int = 64) -> np.ndarray:
    """Adapt HW / HWC / CHW uint8/uint16/float images cleanly into float32 (C, H, W) [0, 1] preserving NaN."""
    if arr is None or arr.size == 0:
        return np.zeros((channels, default_size, default_size), dtype=np.float32)

    img = arr.astype(np.float32, copy=True)
    if arr.dtype == np.uint8:
        img = img / 255.0
    elif arr.dtype == np.uint16:
        img = img / 65535.0
    else:
        fin = np.isfinite(img)
        if fin.any() and float(np.max(img[fin])) > 1.5:
            img[fin] = img[fin] / 255.0

    if img.ndim == 2:
        img = np.repeat(img[None, :, :], channels, axis=0) if channels > 1 else img[None, :, :]
    elif img.ndim == 3:
        # Handle channel-last (H, W, C) arrays transparently when last dim looks like channels
        if img.shape[0] not in (1, 3, 4) and img.shape[-1] in (1, 3, 4):
            img = np.transpose(img, (2, 0, 1))
        if img.shape[0] == 1 and channels == 3:
            img = np.repeat(img, 3, axis=0)
        elif img.shape[0] >= channels and channels in (1, 3):
            img = img[:channels] if channels == 3 else img.mean(axis=0, keepdims=True)
    return np.ascontiguousarray(img, dtype=np.float32)


def _coerce_point_cloud(
    pts: Optional[np.ndarray],
    mask: Optional[np.ndarray],
    fallback_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Adapt missing or (N, 3) point clouds safely into (N, 4) float32 + (N,) mask."""
    if pts is None or pts.size == 0:
        return np.zeros((fallback_len, 4), dtype=np.float32), np.zeros((fallback_len,), dtype=np.float32)
    p = np.asarray(pts, dtype=np.float32)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.shape[1] < 4:
        pad = np.zeros((p.shape[0], 4 - p.shape[1]), dtype=np.float32)
        p = np.concatenate([p, pad], axis=1)
    elif p.shape[1] > 4:
        p = p[:, :4]

    if mask is None:
        m = np.ones((p.shape[0],), dtype=np.float32)
    else:
        m = np.asarray(mask, dtype=np.float32).reshape(-1)
        if len(m) < len(p):
            m = np.pad(m, (0, len(p) - len(m)), constant_values=0.0)
        elif len(m) > len(p):
            m = m[: len(p)]
    return np.ascontiguousarray(p, dtype=np.float32), np.ascontiguousarray(m, dtype=np.float32)


def _coerce_imu(arr: Optional[np.ndarray]) -> np.ndarray:
    if arr is None or arr.size == 0:
        return np.zeros((16, 6), dtype=np.float32)
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.shape[1] < 6:
        a = np.pad(a, ((0, 0), (0, 6 - a.shape[1])), constant_values=0.0)
    elif a.shape[1] > 6:
        a = a[:, :6]
    if a.shape[0] < 3:
        a = np.pad(a, ((0, 3 - a.shape[0]), (0, 0)), mode="edge")
    return np.ascontiguousarray(a, dtype=np.float32)


def _coerce_gps(arr: Optional[np.ndarray]) -> np.ndarray:
    if arr is None or arr.size == 0:
        return np.zeros((4,), dtype=np.float32)
    g = np.asarray(arr, dtype=np.float32).reshape(-1)
    if len(g) < 4:
        g = np.pad(g, (0, 4 - len(g)), constant_values=0.0)
    return np.ascontiguousarray(g[:4], dtype=np.float32)


def load_shard_tensors(shard_path: Path) -> Dict[str, np.ndarray]:
    """Load an exported replay .npz shard with defensive normalization across real dataset layouts."""
    if not shard_path.exists():
        raise FileNotFoundError(f"Missing sample shard: {shard_path}")
    with np.load(shard_path) as npz:
        raw = {k: npz[k].copy() for k in npz.files}

    lidar_pts, lidar_mask = _coerce_point_cloud(raw.get("lidar_pts"), raw.get("lidar_mask"), fallback_len=64)
    radar_pts, radar_mask = _coerce_point_cloud(raw.get("radar_pts"), raw.get("radar_mask"), fallback_len=32)

    return {
        "rgb": _coerce_image_tensor(raw.get("rgb"), channels=3),
        "thermal": _coerce_image_tensor(raw.get("thermal"), channels=1),
        "lidar_pts": lidar_pts,
        "lidar_mask": lidar_mask,
        "radar_pts": radar_pts,
        "radar_mask": radar_mask,
        "imu_seq": _coerce_imu(raw.get("imu_seq")),
        "gps_vec": _coerce_gps(raw.get("gps_vec")),
    }


def _safe_scale_vector(raw_val: Any, length: int, default_val: float = 1.0) -> np.ndarray:
    arr = np.asarray(raw_val, dtype=np.float32).reshape(-1) if raw_val is not None else np.array([], dtype=np.float32)
    if arr.size == 1:
        out = np.full((length,), float(arr[0]), dtype=np.float32)
    elif arr.size >= length:
        out = arr[:length].copy()
    else:
        out = np.pad(arr, (0, length - arr.size), constant_values=default_val)
    return np.where(np.abs(out) < 1e-6, default_val, out)


def prepare_model_batch(
    raw_tensors: Dict[str, np.ndarray],
    health_info: Dict[str, Dict[str, Any]],
    norm_stats: Dict[str, Any],
    device: torch.device,
    target_image_size: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Normalize tensors cleanly (replacing NaNs, resizing mismatched spatial shapes) for inference."""
    rgb_clean = np.nan_to_num(raw_tensors["rgb"], nan=0.0, posinf=1.0, neginf=0.0)
    th_clean = np.nan_to_num(raw_tensors["thermal"], nan=0.0, posinf=1.0, neginf=0.0)

    rgb_mean = _safe_scale_vector(norm_stats.get("rgb_mean"), 3, 0.5)[:, None, None]
    rgb_std = _safe_scale_vector(norm_stats.get("rgb_std"), 3, 0.25)[:, None, None]
    rgb_norm = (rgb_clean - rgb_mean) / rgb_std

    th_mean = float(norm_stats.get("thermal_mean", 0.5))
    th_std = max(1e-5, abs(float(norm_stats.get("thermal_std", 0.25))))
    th_norm = (th_clean - th_mean) / th_std

    lidar_scale = _safe_scale_vector(norm_stats.get("lidar_scale"), 4, 1.0)
    radar_scale = _safe_scale_vector(norm_stats.get("radar_scale"), 4, 1.0)
    lidar_pts = np.nan_to_num(raw_tensors["lidar_pts"], nan=0.0) / lidar_scale
    radar_pts = np.nan_to_num(raw_tensors["radar_pts"], nan=0.0) / radar_scale
    lidar_mask = np.nan_to_num(raw_tensors["lidar_mask"], nan=0.0)
    radar_mask = np.nan_to_num(raw_tensors["radar_mask"], nan=0.0)
    imu_seq = np.nan_to_num(raw_tensors["imu_seq"], nan=0.0)
    gps_vec = np.nan_to_num(raw_tensors["gps_vec"], nan=0.0)

    rgb_t = torch.from_numpy(rgb_norm[None]).float().to(device)
    th_t = torch.from_numpy(th_norm[None]).float().to(device)
    if target_image_size is not None and int(target_image_size) >= 16:
        sz = int(target_image_size)
        if tuple(rgb_t.shape[-2:]) != (sz, sz):
            rgb_t = F.interpolate(rgb_t, size=(sz, sz), mode="bilinear", align_corners=False)
        if tuple(th_t.shape[-2:]) != (sz, sz):
            th_t = F.interpolate(th_t, size=(sz, sz), mode="bilinear", align_corners=False)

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
        "rgb": rgb_t,
        "thermal": th_t,
        "lidar_pts": torch.from_numpy(lidar_pts[None]).float().to(device),
        "lidar_mask": torch.from_numpy(lidar_mask[None]).float().to(device),
        "radar_pts": torch.from_numpy(radar_pts[None]).float().to(device),
        "radar_mask": torch.from_numpy(radar_mask[None]).float().to(device),
        "imu_seq": torch.from_numpy(imu_seq[None]).float().to(device),
        "gps_vec": torch.from_numpy(gps_vec[None]).float().to(device),
        "avail_mask": torch.tensor([avail_vec], dtype=torch.float32, device=device),
        "sync_elig": torch.tensor([sync_vec], dtype=torch.float32, device=device),
        "quality": torch.tensor([qual_vec], dtype=torch.float32, device=device),
        "delta_t": torch.tensor([delta_vec], dtype=torch.float32, device=device),
        "health_feats": torch.from_numpy(health_mat[None]).float().to(device),
    }
