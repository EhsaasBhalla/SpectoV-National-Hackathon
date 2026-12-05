"""Strategy handlers per sensor modality kind (image, point cloud, timeseries, state vector)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import io
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F

_THERMAL_STOPS = np.array([0.0, 0.25, 0.55, 0.80, 1.0], dtype=np.float32)
_THERMAL_RGB = np.array(
    [
        [11, 7, 36],
        [90, 24, 122],
        [196, 60, 78],
        [245, 158, 11],
        [254, 240, 138],
    ],
    dtype=np.float32,
)


@dataclass(frozen=True)
class ModalitySpec:
    """Declarative specification for one physical sensor stream within a DomainPack."""

    sensor_id: str
    handler_type: str
    display_name: str
    short_label: str
    viewer_type: str
    tensor_key: str
    mask_key: Optional[str] = None
    viewer_group: Optional[str] = None
    norm_keys: Tuple[str, ...] = ()
    default_shape: Tuple[int, ...] = ()
    channels: Tuple[str, ...] = ()
    corruption_presets: Tuple[str, ...] = ()
    default_degradation: Dict[str, Any] = field(default_factory=dict)
    unit_cost_usd: float = 0.0
    power_w: float = 0.0
    bom_featured: bool = False
    color_var: Optional[str] = None
    config: Dict[str, Any] = field(default_factory=dict)

    def to_public_dict(self) -> Dict[str, Any]:
        return {
            "id": self.sensor_id,
            "handler_type": self.handler_type,
            "label": self.display_name,
            "short_label": self.short_label,
            "viewer_type": self.viewer_type,
            "viewer_group": self.viewer_group,
            "tensor_key": self.tensor_key,
            "mask_key": self.mask_key,
            "default_shape": list(self.default_shape),
            "channels": list(self.channels),
            "corruption_presets": list(self.corruption_presets),
            "default_degradation": dict(self.default_degradation),
            "unit_cost_usd": float(self.unit_cost_usd),
            "power_w": float(self.power_w),
            "bom_featured": bool(self.bom_featured),
            "color_var": self.color_var,
        }


def _safe_mean_prob(probs: Optional[np.ndarray]) -> float:
    if probs is None or probs.size == 0:
        return 0.0
    return float(np.clip((1.0 - probs[:, 0]).mean(), 0.0, 1.0))


def _norm_quad(q: Sequence[float]) -> List[float]:
    arr = np.clip(np.asarray(q, dtype=np.float32), 0.0, None)
    mx = float(arr.max()) if arr.size else 0.0
    if mx > 1e-6:
        arr = arr / mx
    return [round(float(v), 4) for v in arr[:4]]


def _norm_simplex3(r: Sequence[float]) -> List[float]:
    arr = np.clip(np.asarray(r, dtype=np.float32), 0.0, None)
    s = float(arr.sum())
    if s > 1e-6:
        arr = arr / s
    else:
        arr = np.array([0.3333, 0.3333, 0.3334], dtype=np.float32)
    return [round(float(v), 4) for v in arr[:3]]


def _safe_scale_vector(raw_val: Any, length: int, default_val: float = 1.0) -> np.ndarray:
    arr = np.asarray(raw_val, dtype=np.float32).reshape(-1) if raw_val is not None else np.array([], dtype=np.float32)
    if arr.size == 1:
        out = np.full((length,), float(arr[0]), dtype=np.float32)
    elif arr.size >= length:
        out = arr[:length].copy()
    else:
        out = np.pad(arr, (0, length - arr.size), constant_values=default_val)
    return np.where(np.abs(out) < 1e-6, default_val, out)


def _laplacian_variance(img: np.ndarray) -> float:
    gray = (img.mean(axis=0) if img.ndim == 3 else img).astype(np.float32) * 255.0
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    return float(np.var(lap))


def _hf_noise_mad(img: np.ndarray) -> Tuple[float, float]:
    """Compute high-frequency MAD residual & noise-to-contrast ratio matching V3 sensor audit."""
    pl = (img.mean(axis=0) if img.ndim == 3 else img).astype(np.float32) * 255.0
    if pl.shape[0] < 4 or pl.shape[1] < 4:
        return 0.0, 0.0
    b3 = (
        pl[:-2, :-2] + pl[:-2, 1:-1] + pl[:-2, 2:]
        + pl[1:-1, :-2] + pl[1:-1, 1:-1] + pl[1:-1, 2:]
        + pl[2:, :-2] + pl[2:, 1:-1] + pl[2:, 2:]
    ) / 9.0
    res = pl[1:-1, 1:-1] - b3
    med_r = float(np.median(res))
    mad = float(1.4826 * np.median(np.abs(res - med_r)))
    ratio = mad / max(float(b3.std()), 8.0)
    return mad, ratio


def _is_frozen_tensor(cur_arr: np.ndarray, prev_arr: Optional[np.ndarray], tol: float = 1e-6) -> bool:
    if prev_arr is None or cur_arr.shape != prev_arr.shape:
        return False
    fin = np.isfinite(cur_arr) & np.isfinite(prev_arr)
    if not fin.any():
        return False
    return float(np.max(np.abs(cur_arr[fin] - prev_arr[fin]))) < tol


class ModalityHandler(ABC):
    """Unified interface for domain-extensible physical signal processing."""

    handler_type: str = ""

    @abstractmethod
    def coerce_raw(
        self,
        raw: Dict[str, Any],
        spec: ModalitySpec,
        default_image_size: int = 64,
    ) -> Dict[str, np.ndarray]:
        """Coerce raw numpy/npz inputs into canonical shapes and dtypes preserving NaNs."""

    @abstractmethod
    def normalize_for_model(
        self,
        raw_tensors: Dict[str, np.ndarray],
        norm_stats: Dict[str, Any],
        device: torch.device,
        target_image_size: Optional[int],
        spec: ModalitySpec,
    ) -> Dict[str, torch.Tensor]:
        """Convert validated tensors into normalized PyTorch batch tensors (batch=1)."""

    @abstractmethod
    def assess_health(
        self,
        sample_tensors: Dict[str, np.ndarray],
        elig_row: Dict[str, Any],
        health_cfg: Dict[str, Any],
        prev_tensors: Optional[Dict[str, Any]],
        spec: ModalitySpec,
    ) -> Tuple[float, float, float, Optional[str], Optional[str]]:
        """Return (quality, finite_frac, extra_stat, malformed_reason, degraded_reason)."""

    @abstractmethod
    def apply_corruption(
        self,
        out_tensors: Dict[str, Any],
        ctype: str,
        severity: int,
        rng: np.random.Generator,
        spec: ModalitySpec,
    ) -> None:
        """Apply seeded synthetic degradation in-place on copied sample tensors."""

    @abstractmethod
    def extract_descriptor(
        self,
        sample_tensors: Dict[str, np.ndarray],
        spec: ModalitySpec,
    ) -> Tuple[List[float], List[float], float, float, Dict[str, Any]]:
        """Return (spatial_map_2x2, range_profile_3, activity_scalar, motion_scalar, summary_metrics)."""

    @abstractmethod
    def render_preview(
        self,
        sample_tensors: Dict[str, np.ndarray],
        spec: ModalitySpec,
        max_points: int = 2048,
    ) -> Tuple[str, Any]:
        """Return (mimetype_or_kind, payload) for API preview routes."""

    @abstractmethod
    def dummy_batch_tensors(
        self,
        model_cfg: Dict[str, Any],
        device: torch.device,
        spec: ModalitySpec,
    ) -> Dict[str, torch.Tensor]:
        """Allocate zeroed batch=1 tensors matching expected forward() keys for warmup."""


class Image2DHandler(ModalityHandler):
    """Handler for 2D raster modalities (RGB, Thermal IR, Depth maps)."""

    handler_type = "image_2d"

    @staticmethod
    def _channels(spec: ModalitySpec) -> int:
        if spec.default_shape and len(spec.default_shape) == 3:
            return max(1, int(spec.default_shape[0]))
        return max(1, int(spec.config.get("channels", 1)))

    def coerce_raw(
        self,
        raw: Dict[str, Any],
        spec: ModalitySpec,
        default_image_size: int = 64,
    ) -> Dict[str, np.ndarray]:
        arr = raw.get(spec.tensor_key)
        channels = self._channels(spec)
        if arr is None or np.asarray(arr).size == 0:
            return {spec.tensor_key: np.zeros((channels, default_image_size, default_image_size), dtype=np.float32)}

        img = np.asarray(arr).astype(np.float32, copy=True)
        if np.asarray(arr).dtype == np.uint8:
            img = img / 255.0
        elif np.asarray(arr).dtype == np.uint16:
            img = img / 65535.0
        else:
            fin = np.isfinite(img)
            if fin.any() and float(np.max(img[fin])) > 1.5:
                img[fin] = img[fin] / 255.0

        if img.ndim == 2:
            img = np.repeat(img[None, :, :], channels, axis=0) if channels > 1 else img[None, :, :]
        elif img.ndim == 3:
            if img.shape[0] not in (1, 3, 4) and img.shape[-1] in (1, 3, 4):
                img = np.transpose(img, (2, 0, 1))
            if img.shape[0] == 1 and channels == 3:
                img = np.repeat(img, 3, axis=0)
            elif img.shape[0] >= channels and channels in (1, 3):
                img = img[:channels] if channels == 3 else img.mean(axis=0, keepdims=True)
        return {spec.tensor_key: np.ascontiguousarray(img, dtype=np.float32)}

    def normalize_for_model(
        self,
        raw_tensors: Dict[str, np.ndarray],
        norm_stats: Dict[str, Any],
        device: torch.device,
        target_image_size: Optional[int],
        spec: ModalitySpec,
    ) -> Dict[str, torch.Tensor]:
        channels = self._channels(spec)
        raw_arr = raw_tensors.get(spec.tensor_key)
        if raw_arr is None:
            raw_arr = np.zeros((channels, target_image_size or 64, target_image_size or 64), dtype=np.float32)
        clean = np.nan_to_num(raw_arr, nan=0.0, posinf=1.0, neginf=0.0)

        mean_key = spec.norm_keys[0] if len(spec.norm_keys) > 0 else f"{spec.sensor_id}_mean"
        std_key = spec.norm_keys[1] if len(spec.norm_keys) > 1 else f"{spec.sensor_id}_std"
        if channels > 1:
            mean_v = _safe_scale_vector(norm_stats.get(mean_key), channels, 0.5)[:, None, None]
            std_v = _safe_scale_vector(norm_stats.get(std_key), channels, 0.25)[:, None, None]
            normed = (clean - mean_v) / np.maximum(np.abs(std_v), 1e-5)
        else:
            m_val = float(norm_stats.get(mean_key, 0.5)) if not isinstance(norm_stats.get(mean_key), list) else float(norm_stats[mean_key][0])
            s_raw = norm_stats.get(std_key, 0.25)
            s_val = float(s_raw[0]) if isinstance(s_raw, list) and s_raw else float(s_raw)
            normed = (clean - m_val) / max(1e-5, abs(s_val))

        t = torch.from_numpy(normed[None]).float().to(device)
        if target_image_size is not None and int(target_image_size) >= 16:
            sz = int(target_image_size)
            if tuple(t.shape[-2:]) != (sz, sz):
                t = F.interpolate(t, size=(sz, sz), mode="bilinear", align_corners=False)
        return {spec.tensor_key: t}

    def assess_health(
        self,
        sample_tensors: Dict[str, np.ndarray],
        elig_row: Dict[str, Any],
        health_cfg: Dict[str, Any],
        prev_tensors: Optional[Dict[str, Any]],
        spec: ModalitySpec,
    ) -> Tuple[float, float, float, Optional[str], Optional[str]]:
        img = sample_tensors[spec.tensor_key]
        finite_frac = float(np.isfinite(img).mean())
        clean_img = np.nan_to_num(img, nan=0.0)
        std = float(clean_img.std()) * 255.0
        lap_var = _laplacian_variance(clean_img)

        min_img_std = float(health_cfg.get("min_image_std", 2.0))
        min_lap_var = float(health_cfg.get("min_laplacian_var", 8.0))
        deg_enter_q = float(health_cfg.get("degraded_enter_quality", 0.45))

        is_thermal = bool(spec.config.get("is_thermal", self._channels(spec) == 1))
        lap_thresh = min_lap_var * (0.5 if is_thermal else 1.0)
        sat_frac = float(((clean_img <= 0.01) | (clean_img >= 0.99)).mean())

        hf_cfg_key = spec.config.get("hf_mad_key", "max_thermal_hf_mad" if is_thermal else "max_rgb_hf_mad")
        max_hf_raw = health_cfg.get(hf_cfg_key)
        hf_flagged = False
        noise_factor = 1.0
        if max_hf_raw is not None:
            max_hf = float(max_hf_raw)
            ratio_floor = (0.48 if is_thermal else 0.55) if max_hf < 35.0 else 1.2
            hf_mad, hf_ratio = _hf_noise_mad(clean_img)
            if hf_mad > max_hf and hf_ratio > ratio_floor:
                hf_flagged = True
                denom_scale = 25.0 if is_thermal else 28.0
                floor_w = 0.12 if is_thermal else 0.15
                noise_factor = float(np.clip(1.0 - max(0.0, hf_mad - max_hf) / denom_scale, floor_w, 1.0))

        if is_thermal:
            blur_factor = min(lap_var / max(lap_thresh * 2.0, 1.0), 1.0)
            quality = float(
                np.clip(
                    finite_frac * (1.0 - 0.5 * sat_frac) * min(std / 12.0, 1.0) * blur_factor * noise_factor,
                    0.0,
                    1.0,
                )
            )
            extra_stat = float(min(std / 30.0, 1.0))
            flat_reason = "contrast_or_blur"
        else:
            gx = float(np.abs(np.diff(clean_img.mean(axis=0), axis=1)).mean()) * 255.0
            blur_factor = min(lap_var / max(lap_thresh * 2.5, 1.0), 1.0)
            quality = float(
                np.clip(
                    finite_frac * (1.0 - 0.6 * sat_frac) * min(std / 20.0, 1.0) * min(gx / 4.0, 1.0) * blur_factor * noise_factor,
                    0.0,
                    1.0,
                )
            )
            extra_stat = float(min(lap_var / 100.0, 1.0))
            flat_reason = "blur_or_flat"

        degraded_reason: Optional[str] = None
        if lap_var < lap_thresh or std < min_img_std:
            quality = min(quality, deg_enter_q * 0.8)
            degraded_reason = flat_reason
        elif hf_flagged:
            quality = min(quality, deg_enter_q * 0.72)
            degraded_reason = "high_freq_noise"

        malformed_reason: Optional[str] = None
        if prev_tensors is not None and _is_frozen_tensor(img, prev_tensors.get(spec.tensor_key)):
            malformed_reason = "frozen_frame"

        return quality, finite_frac, extra_stat, malformed_reason, degraded_reason

    def apply_corruption(
        self,
        out_tensors: Dict[str, Any],
        ctype: str,
        severity: int,
        rng: np.random.Generator,
        spec: ModalitySpec,
    ) -> None:
        img = out_tensors[spec.tensor_key]
        channels = self._channels(spec)
        if ctype == "blur":
            if channels >= 3:
                pil = Image.fromarray((np.clip(np.transpose(img, (1, 2, 0)), 0, 1) * 255).astype(np.uint8))
                pil = pil.filter(ImageFilter.GaussianBlur(radius=1.5 * severity))
                out_tensors[spec.tensor_key] = np.transpose(np.asarray(pil, np.float32) / 255.0, (2, 0, 1))
            else:
                plane = np.clip(img[0] if img.ndim == 3 else img, 0.0, 1.0)
                pil = Image.fromarray((plane * 255).astype(np.uint8), mode="L").filter(
                    ImageFilter.GaussianBlur(radius=1.5 * severity)
                )
                out_tensors[spec.tensor_key] = (np.asarray(pil, np.float32) / 255.0)[None, :, :]
        elif ctype == "noise":
            out_tensors[spec.tensor_key] = np.clip(
                img + rng.normal(0.0, 0.08 * severity, size=img.shape).astype(np.float32),
                0.0,
                1.0,
            )
        elif ctype == "exposure":
            out_tensors[spec.tensor_key] = np.clip(img * (0.35 ** severity if severity > 0 else 1.0), 0.0, 1.0)
        elif ctype == "occlusion":
            h, w = img.shape[1], img.shape[2]
            bh, bw = int(h * min(0.85, 0.25 * severity)), int(w * min(0.85, 0.25 * severity))
            y0, x0 = int(rng.integers(0, max(1, h - bh))), int(rng.integers(0, max(1, w - bw)))
            out_tensors[spec.tensor_key][:, y0 : y0 + bh, x0 : x0 + bw] = 0.0
        elif ctype == "contrast_loss":
            mu = float(img.mean())
            alpha = max(0.02, 1.0 - 0.32 * severity)
            out_tensors[spec.tensor_key] = np.clip(mu + alpha * (img - mu), 0.0, 1.0)
        elif ctype == "saturation":
            out_tensors[spec.tensor_key] = np.clip(img + 0.25 * severity, 0.0, 1.0)

    def extract_descriptor(
        self,
        sample_tensors: Dict[str, np.ndarray],
        spec: ModalitySpec,
    ) -> Tuple[List[float], List[float], float, float, Dict[str, Any]]:
        is_thermal = bool(spec.config.get("is_thermal", self._channels(spec) == 1))
        img = sample_tensors[spec.tensor_key]
        clean = np.nan_to_num(img, nan=0.0).astype(np.float32)
        plane = clean.mean(axis=0) if clean.ndim == 3 else clean
        h, w = plane.shape[:2]
        if h < 4 or w < 4:
            quad = [0.0, 0.0, 0.0, 0.0]
            act = 0.0
            ctr = 0.0
        else:
            mh, mw = h // 2, w // 2
            gx = np.abs(np.diff(plane, axis=1, prepend=plane[:, :1]))
            gy = np.abs(np.diff(plane, axis=0, prepend=plane[:1, :]))
            edge = gx + gy
            if is_thermal:
                med = float(np.median(plane))
                act_map = np.maximum(0.0, plane - med) * 0.65 + edge * 0.35
            else:
                act_map = edge * 0.75 + np.abs(plane - float(plane.mean())) * 0.25
            quads = [
                float(act_map[:mh, :mw].mean()),
                float(act_map[:mh, mw:].mean()),
                float(act_map[mh:, :mw].mean()),
                float(act_map[mh:, mw:].mean()),
            ]
            quad = _norm_quad(quads)
            act = round(float(np.clip(act_map.mean() * 4.0, 0.0, 1.0)), 4)
            ctr = round(float(np.clip(plane.std() * 3.0, 0.0, 1.0)), 4)

        if is_thermal:
            peak = round(float(np.clip(np.nan_to_num(img).max(), 0.0, 1.0)), 4)
            rng3 = [quad[2] * 0.5 + quad[3] * 0.5, act, ctr * 0.5]
            motion = round(float(act * 0.5), 4)
            summary = {"hotspot_energy": act, "thermal_contrast": ctr, "peak_intensity": peak}
        else:
            lum = round(float(np.clip(np.nan_to_num(img).mean(), 0.0, 1.0)), 4)
            rng3 = [quad[2] * 0.5 + quad[3] * 0.5, act, lum * 0.5]
            motion = round(float(act * 0.6), 4)
            summary = {"edge_activity": act, "contrast": ctr, "luminance_mean": lum}
        return quad, rng3, act, motion, summary

    def render_preview(
        self,
        sample_tensors: Dict[str, np.ndarray],
        spec: ModalitySpec,
        max_points: int = 2048,
    ) -> Tuple[str, Any]:
        del max_points
        channels = self._channels(spec)
        raw = sample_tensors[spec.tensor_key]
        if channels >= 3:
            arr = np.clip(np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            hwc = np.transpose((arr * 255.0).astype(np.uint8), (1, 2, 0))
            img = Image.fromarray(hwc, mode="RGB")
        else:
            arr = np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=0.0)
            plane = np.clip(arr[0] if arr.ndim == 3 else arr, 0.0, 1.0).astype(np.float32)
            colormap = spec.config.get("colormap", "thermal")
            if colormap == "grayscale":
                img = Image.fromarray((plane * 255.0).astype(np.uint8), mode="L").convert("RGB")
            else:
                rgb_plane = np.stack(
                    [np.interp(plane, _THERMAL_STOPS, _THERMAL_RGB[:, ch]) for ch in range(3)],
                    axis=-1,
                ).astype(np.uint8)
                img = Image.fromarray(rgb_plane, mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=4)
        return "image/png", buf.getvalue()

    def dummy_batch_tensors(
        self,
        model_cfg: Dict[str, Any],
        device: torch.device,
        spec: ModalitySpec,
    ) -> Dict[str, torch.Tensor]:
        channels = self._channels(spec)
        img_sz = int(model_cfg.get("image_size", spec.default_shape[-1] if spec.default_shape else 64))
        return {spec.tensor_key: torch.zeros((1, channels, img_sz, img_sz), dtype=torch.float32, device=device)}


class PointCloud4DHandler(ModalityHandler):
    """Handler for 3D + feature point clouds (LiDAR, mmWave Radar, 3D Sonar)."""

    handler_type = "point_cloud_4d"

    @staticmethod
    def _mask_key(spec: ModalitySpec) -> str:
        return spec.mask_key or f"{spec.sensor_id}_mask"

    @staticmethod
    def _fallback_len(spec: ModalitySpec) -> int:
        return int(spec.config.get("fallback_points", spec.default_shape[0] if spec.default_shape else 64))

    def coerce_raw(
        self,
        raw: Dict[str, Any],
        spec: ModalitySpec,
        default_image_size: int = 64,
    ) -> Dict[str, np.ndarray]:
        del default_image_size
        pts = raw.get(spec.tensor_key)
        mask = raw.get(self._mask_key(spec))
        fb_len = self._fallback_len(spec)
        feat_dim = int(spec.default_shape[1] if len(spec.default_shape) == 2 else 4)

        if pts is None or np.asarray(pts).size == 0:
            return {
                spec.tensor_key: np.zeros((fb_len, feat_dim), dtype=np.float32),
                self._mask_key(spec): np.zeros((fb_len,), dtype=np.float32),
            }
        p = np.asarray(pts, dtype=np.float32)
        if p.ndim == 1:
            p = p.reshape(1, -1)
        if p.shape[1] < feat_dim:
            p = np.concatenate([p, np.zeros((p.shape[0], feat_dim - p.shape[1]), dtype=np.float32)], axis=1)
        elif p.shape[1] > feat_dim:
            p = p[:, :feat_dim]

        if mask is None:
            m = np.ones((p.shape[0],), dtype=np.float32)
        else:
            m = np.asarray(mask, dtype=np.float32).reshape(-1)
            if len(m) < len(p):
                m = np.pad(m, (0, len(p) - len(m)), constant_values=0.0)
            elif len(m) > len(p):
                m = m[: len(p)]
        return {
            spec.tensor_key: np.ascontiguousarray(p, dtype=np.float32),
            self._mask_key(spec): np.ascontiguousarray(m, dtype=np.float32),
        }

    def normalize_for_model(
        self,
        raw_tensors: Dict[str, np.ndarray],
        norm_stats: Dict[str, Any],
        device: torch.device,
        target_image_size: Optional[int],
        spec: ModalitySpec,
    ) -> Dict[str, torch.Tensor]:
        del target_image_size
        feat_dim = int(spec.default_shape[1] if len(spec.default_shape) == 2 else 4)
        scale_key = spec.norm_keys[0] if spec.norm_keys else f"{spec.sensor_id}_scale"
        scale = _safe_scale_vector(norm_stats.get(scale_key), feat_dim, 1.0)
        pts = np.nan_to_num(raw_tensors[spec.tensor_key], nan=0.0) / scale
        msk = np.nan_to_num(raw_tensors[self._mask_key(spec)], nan=0.0)
        return {
            spec.tensor_key: torch.from_numpy(pts[None]).float().to(device),
            self._mask_key(spec): torch.from_numpy(msk[None]).float().to(device),
        }

    def assess_health(
        self,
        sample_tensors: Dict[str, np.ndarray],
        elig_row: Dict[str, Any],
        health_cfg: Dict[str, Any],
        prev_tensors: Optional[Dict[str, Any]],
        spec: ModalitySpec,
    ) -> Tuple[float, float, float, Optional[str], Optional[str]]:
        del elig_row
        pts = sample_tensors[spec.tensor_key]
        pm = sample_tensors[self._mask_key(spec)] > 0.5
        valid_pts = pts[pm]
        density_check = bool(spec.config.get("density_check", True))
        min_pt_ratio = float(health_cfg.get("min_point_count_ratio", 0.15))
        deg_enter_q = float(health_cfg.get("degraded_enter_quality", 0.45))

        malformed_reason: Optional[str] = None
        degraded_reason: Optional[str] = None
        if density_check:
            finite_frac = float(np.isfinite(valid_pts).mean()) if len(valid_pts) > 0 else 0.0
            fin_pts = valid_pts[np.isfinite(valid_pts).all(axis=1)] if len(valid_pts) > 0 else np.zeros((0, 4), np.float32)
            count_ratio = float(pm.mean())
            spread = float(fin_pts[:, :3].std()) if len(fin_pts) > 2 else 0.0
            quality = float(np.clip(finite_frac * min(count_ratio / 0.5, 1.0) * min(spread / 2.0, 1.0), 0.0, 1.0))
            if count_ratio < min_pt_ratio:
                quality = min(quality, deg_enter_q * 0.8)
                degraded_reason = "low_point_density"
        else:
            finite_frac = float(np.isfinite(valid_pts).mean()) if pm.any() else 1.0
            count_ratio = float(pm.mean())
            quality = float(np.clip(0.55 + 0.45 * count_ratio, 0.0, 1.0)) if finite_frac > 0.9 else 0.0

        if prev_tensors is not None and pm.any() and _is_frozen_tensor(pts, prev_tensors.get(spec.tensor_key)):
            malformed_reason = "frozen_scan"
        return quality, finite_frac, count_ratio, malformed_reason, degraded_reason

    def apply_corruption(
        self,
        out_tensors: Dict[str, Any],
        ctype: str,
        severity: int,
        rng: np.random.Generator,
        spec: ModalitySpec,
    ) -> None:
        pts_k = spec.tensor_key
        msk_k = self._mask_key(spec)
        if ctype == "point_dropout":
            keep_prob = max(0.05, 1.0 - 0.28 * severity)
            drop = rng.random(out_tensors[msk_k].shape) > keep_prob
            out_tensors[msk_k][drop] = 0.0
            out_tensors[pts_k][drop] = 0.0
        elif ctype == "jitter":
            out_tensors[pts_k][:, :3] += rng.normal(0.0, 0.25 * severity, size=out_tensors[pts_k][:, :3].shape).astype(np.float32)
        elif ctype == "range_truncation":
            max_r = max(5.0, 45.0 - 12.0 * severity)
            dist = np.linalg.norm(out_tensors[pts_k][:, :3], axis=1)
            kill = dist > max_r
            out_tensors[msk_k][kill] = 0.0
            out_tensors[pts_k][kill] = 0.0

    def extract_descriptor(
        self,
        sample_tensors: Dict[str, np.ndarray],
        spec: ModalitySpec,
    ) -> Tuple[List[float], List[float], float, float, Dict[str, Any]]:
        pts = sample_tensors[spec.tensor_key]
        mask = sample_tensors[self._mask_key(spec)]
        valid = mask > 0.5
        p = pts[valid]
        if len(p) == 0:
            return [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0, 0.0, {}
        fin = np.isfinite(p).all(axis=1)
        p = p[fin]
        if len(p) == 0:
            return [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0, 0.0, {}

        x, y = p[:, 0], p[:, 1]
        dist = np.linalg.norm(p[:, :3], axis=1)
        quad = _norm_quad([
            float(((x < 0.0) & (y >= 0.0)).sum()),
            float(((x >= 0.0) & (y >= 0.0)).sum()),
            float(((x < 0.0) & (y < 0.0)).sum()),
            float(((x >= 0.0) & (y < 0.0)).sum()),
        ])
        rng3 = _norm_simplex3([
            float((dist < 15.0).sum()),
            float(((dist >= 15.0) & (dist < 30.0)).sum()),
            float((dist >= 30.0).sum()),
        ])
        density = float(np.clip(len(p) / max(float(len(mask)), 1.0), 0.0, 1.0))
        spread = float(np.clip(p[:, :3].std() / 15.0, 0.0, 1.0)) if len(p) > 2 else 0.0

        if bool(spec.config.get("has_doppler", False)):
            doppler = float(np.clip(np.nan_to_num(p[:, 3]).std() / 10.0, 0.0, 1.0)) if len(p) > 1 else 0.0
            act = round(float(np.clip(0.5 * density + 0.5 * doppler, 0.0, 1.0)), 4)
            motion = round(float(doppler), 4)
            summary = {"target_density": round(density, 4), "doppler_spread": round(doppler, 4)}
        else:
            act = round(float(np.clip(0.55 * density + 0.45 * spread, 0.0, 1.0)), 4)
            motion = round(float(spread * 0.5), 4)
            summary = {"point_density": round(density, 4), "spatial_spread": round(spread, 4)}
        return quad, rng3, act, motion, summary

    def render_preview(
        self,
        sample_tensors: Dict[str, np.ndarray],
        spec: ModalitySpec,
        max_points: int = 2048,
    ) -> Tuple[str, Any]:
        valid = sample_tensors[self._mask_key(spec)] > 0.5
        pts = sample_tensors[spec.tensor_key][valid]
        total_valid = int(pts.shape[0])
        cap = max(16, int(max_points))
        if total_valid > cap:
            step = max(1, total_valid // cap)
            pts = pts[::step][:cap]
        channels = list(spec.channels) if spec.channels else ["x", "y", "z", "intensity"]
        return "application/json", {
            "modality": spec.sensor_id,
            "viewer_kind": "point_cloud_bev",
            "total_valid_points": total_valid,
            "returned_points": int(pts.shape[0]),
            "channels": channels,
            "bounds": spec.config.get("bounds", {"x": [-50.0, 50.0], "y": [-50.0, 50.0]}),
            "points": [[round(float(v), 3) for v in row] for row in pts],
        }

    def dummy_batch_tensors(
        self,
        model_cfg: Dict[str, Any],
        device: torch.device,
        spec: ModalitySpec,
    ) -> Dict[str, torch.Tensor]:
        cfg_key = spec.config.get("count_config_key", f"{spec.sensor_id}_points")
        n_pts = int(model_cfg.get(cfg_key, self._fallback_len(spec)))
        feat_dim = int(spec.default_shape[1] if len(spec.default_shape) == 2 else 4)
        return {
            spec.tensor_key: torch.zeros((1, n_pts, feat_dim), dtype=torch.float32, device=device),
            self._mask_key(spec): torch.ones((1, n_pts), dtype=torch.float32, device=device),
        }


class Timeseries1DHandler(ModalityHandler):
    """Handler for fixed/variable window multi-channel time-series streams (IMU, vibration, audio)."""

    handler_type = "timeseries_1d"

    def _dims(self, spec: ModalitySpec) -> Tuple[int, int]:
        steps = int(spec.default_shape[0] if len(spec.default_shape) >= 2 else spec.config.get("default_steps", 16))
        chans = int(spec.default_shape[1] if len(spec.default_shape) >= 2 else max(1, len(spec.channels) or 6))
        return steps, chans

    def coerce_raw(
        self,
        raw: Dict[str, Any],
        spec: ModalitySpec,
        default_image_size: int = 64,
    ) -> Dict[str, np.ndarray]:
        del default_image_size
        steps, chans = self._dims(spec)
        min_steps = int(spec.config.get("min_steps", 3))
        arr = raw.get(spec.tensor_key)
        if arr is None or np.asarray(arr).size == 0:
            return {spec.tensor_key: np.zeros((steps, chans), dtype=np.float32)}
        a = np.asarray(arr, dtype=np.float32)
        if a.ndim == 1:
            a = a.reshape(1, -1)
        if a.shape[1] < chans:
            a = np.pad(a, ((0, 0), (0, chans - a.shape[1])), constant_values=0.0)
        elif a.shape[1] > chans:
            a = a[:, :chans]
        if a.shape[0] < min_steps:
            a = np.pad(a, ((0, min_steps - a.shape[0]), (0, 0)), mode="edge")
        return {spec.tensor_key: np.ascontiguousarray(a, dtype=np.float32)}

    def normalize_for_model(
        self,
        raw_tensors: Dict[str, np.ndarray],
        norm_stats: Dict[str, Any],
        device: torch.device,
        target_image_size: Optional[int],
        spec: ModalitySpec,
    ) -> Dict[str, torch.Tensor]:
        del target_image_size
        arr = np.nan_to_num(raw_tensors[spec.tensor_key], nan=0.0)
        if spec.norm_keys and spec.norm_keys[0] in norm_stats:
            arr = arr / _safe_scale_vector(norm_stats.get(spec.norm_keys[0]), arr.shape[-1], 1.0)
        return {spec.tensor_key: torch.from_numpy(arr[None]).float().to(device)}

    def assess_health(
        self,
        sample_tensors: Dict[str, np.ndarray],
        elig_row: Dict[str, Any],
        health_cfg: Dict[str, Any],
        prev_tensors: Optional[Dict[str, Any]],
        spec: ModalitySpec,
    ) -> Tuple[float, float, float, Optional[str], Optional[str]]:
        del elig_row, health_cfg
        arr = sample_tensors[spec.tensor_key]
        finite_frac = float(np.isfinite(arr).mean())
        clean_arr = np.nan_to_num(arr, nan=0.0)
        flat_reason = str(spec.config.get("freeze_reason", "frozen_imu"))
        malformed_reason: Optional[str] = None
        if len(clean_arr) >= 2 and float(clean_arr.std(axis=0).max()) < 1e-5:
            malformed_reason = flat_reason
        elif prev_tensors is not None and _is_frozen_tensor(arr, prev_tensors.get(spec.tensor_key)):
            malformed_reason = flat_reason
        return 0.85 * finite_frac, finite_frac, finite_frac, malformed_reason, None

    def apply_corruption(
        self,
        out_tensors: Dict[str, Any],
        ctype: str,
        severity: int,
        rng: np.random.Generator,
        spec: ModalitySpec,
    ) -> None:
        if ctype == "noise":
            out_tensors[spec.tensor_key] += rng.normal(
                0.0,
                0.2 * severity,
                size=out_tensors[spec.tensor_key].shape,
            ).astype(np.float32)
        elif ctype == "frozen":
            out_tensors[spec.tensor_key][:] = out_tensors[spec.tensor_key][0:1]

    def extract_descriptor(
        self,
        sample_tensors: Dict[str, np.ndarray],
        spec: ModalitySpec,
    ) -> Tuple[List[float], List[float], float, float, Dict[str, Any]]:
        seq = np.nan_to_num(sample_tensors[spec.tensor_key], nan=0.0)
        if bool(spec.config.get("imu_mode", True)) and seq.shape[1] >= 6:
            acc_std = float(np.clip(seq[:, :3].std() / 2.0, 0.0, 1.0)) if len(seq) > 1 else 0.0
            gyr_mag = float(np.clip(np.abs(seq[:, 3:]).mean() / 1.5, 0.0, 1.0)) if len(seq) > 0 else 0.0
            motion = round(float(np.clip(0.6 * acc_std + 0.4 * gyr_mag, 0.0, 1.0)), 4)
            summary = {"accel_dynamics": round(acc_std, 4), "gyro_rate": round(gyr_mag, 4)}
        else:
            c_std = float(np.clip(seq.std() / 2.0, 0.0, 1.0)) if len(seq) > 1 else 0.0
            c_mag = float(np.clip(np.abs(seq).mean() / 2.0, 0.0, 1.0)) if len(seq) > 0 else 0.0
            motion = round(float(np.clip(0.6 * c_std + 0.4 * c_mag, 0.0, 1.0)), 4)
            summary = {"signal_std": round(c_std, 4), "signal_magnitude": round(c_mag, 4)}
        return [motion, motion, motion, motion], [0.3333, 0.3333, 0.3334], motion, motion, summary

    def render_preview(
        self,
        sample_tensors: Dict[str, np.ndarray],
        spec: ModalitySpec,
        max_points: int = 2048,
    ) -> Tuple[str, Any]:
        del max_points
        arr = np.nan_to_num(sample_tensors[spec.tensor_key], nan=0.0, posinf=0.0, neginf=0.0)
        channels = list(spec.channels) if spec.channels else [f"ch{i}" for i in range(arr.shape[-1])]
        return "application/json", {
            "modality": spec.sensor_id,
            "viewer_kind": "timeseries_1d",
            "channels": channels,
            "steps": int(arr.shape[0]),
            "series": [[round(float(v), 4) for v in row] for row in arr],
            "std_mean": round(float(arr.std(axis=0).mean()), 4) if arr.size else 0.0,
        }

    def dummy_batch_tensors(
        self,
        model_cfg: Dict[str, Any],
        device: torch.device,
        spec: ModalitySpec,
    ) -> Dict[str, torch.Tensor]:
        del model_cfg
        steps, chans = self._dims(spec)
        return {spec.tensor_key: torch.zeros((1, steps, chans), dtype=torch.float32, device=device)}


class VectorTelemetryHandler(ModalityHandler):
    """Handler for low-dimensional kinematic or scalar state vectors (GPS, odom, vitals, barometer)."""

    handler_type = "vector_telemetry"

    def _dim(self, spec: ModalitySpec) -> int:
        if spec.default_shape:
            return max(1, int(spec.default_shape[0]))
        return max(1, len(spec.channels) or 4)

    def coerce_raw(
        self,
        raw: Dict[str, Any],
        spec: ModalitySpec,
        default_image_size: int = 64,
    ) -> Dict[str, np.ndarray]:
        del default_image_size
        dim = self._dim(spec)
        arr = raw.get(spec.tensor_key)
        if arr is None or np.asarray(arr).size == 0:
            return {spec.tensor_key: np.zeros((dim,), dtype=np.float32)}
        g = np.asarray(arr, dtype=np.float32).reshape(-1)
        if len(g) < dim:
            g = np.pad(g, (0, dim - len(g)), constant_values=0.0)
        return {spec.tensor_key: np.ascontiguousarray(g[:dim], dtype=np.float32)}

    def normalize_for_model(
        self,
        raw_tensors: Dict[str, np.ndarray],
        norm_stats: Dict[str, Any],
        device: torch.device,
        target_image_size: Optional[int],
        spec: ModalitySpec,
    ) -> Dict[str, torch.Tensor]:
        del target_image_size
        vec = np.nan_to_num(raw_tensors[spec.tensor_key], nan=0.0)
        if spec.norm_keys and spec.norm_keys[0] in norm_stats:
            vec = vec / _safe_scale_vector(norm_stats.get(spec.norm_keys[0]), len(vec), 1.0)
        return {spec.tensor_key: torch.from_numpy(vec[None]).float().to(device)}

    def assess_health(
        self,
        sample_tensors: Dict[str, np.ndarray],
        elig_row: Dict[str, Any],
        health_cfg: Dict[str, Any],
        prev_tensors: Optional[Dict[str, Any]],
        spec: ModalitySpec,
    ) -> Tuple[float, float, float, Optional[str], Optional[str]]:
        del elig_row, health_cfg
        arr = sample_tensors[spec.tensor_key]
        finite_frac = float(np.isfinite(arr).mean())
        malformed_reason: Optional[str] = None
        jump_reason = str(spec.config.get("jump_reason", "gps_impossible_jump"))

        if bool(spec.config.get("kinematic_gps", True)) and len(arr) >= 2:
            dx_abs = float(abs(arr[0])) if len(arr) >= 1 and np.isfinite(arr[0]) else 0.0
            dy_abs = float(abs(arr[1])) if len(arr) >= 2 and np.isfinite(arr[1]) else 0.0
            spd_abs = float(abs(arr[2])) if len(arr) >= 3 and np.isfinite(arr[2]) else 0.0
            prev_vec = prev_tensors.get(spec.tensor_key) if prev_tensors is not None else None
            if prev_vec is not None and len(prev_vec) >= 2 and np.isfinite(prev_vec[:2]).all() and np.isfinite(arr[:2]).all():
                step_dx = float(abs(arr[0] - prev_vec[0]))
                step_dy = float(abs(arr[1] - prev_vec[1]))
                if spd_abs > 60.0 or step_dx > 100.0 or step_dy > 100.0:
                    malformed_reason = jump_reason
            else:
                if spd_abs > 60.0 or (100.0 < dx_abs <= 10000.0) or (100.0 < dy_abs <= 10000.0):
                    malformed_reason = jump_reason
        elif prev_tensors is not None and spec.config.get("max_step_delta") is not None:
            prev_vec = prev_tensors.get(spec.tensor_key)
            if prev_vec is not None and prev_vec.shape == arr.shape and np.isfinite(arr).all() and np.isfinite(prev_vec).all():
                if float(np.max(np.abs(arr - prev_vec))) > float(spec.config["max_step_delta"]):
                    malformed_reason = jump_reason
        return 0.85 * finite_frac, finite_frac, finite_frac, malformed_reason, None

    def apply_corruption(
        self,
        out_tensors: Dict[str, Any],
        ctype: str,
        severity: int,
        rng: np.random.Generator,
        spec: ModalitySpec,
    ) -> None:
        arr = out_tensors[spec.tensor_key]
        if ctype == "jitter":
            out_tensors[spec.tensor_key] = arr + rng.normal(0.0, 1.5 * severity, size=arr.shape).astype(np.float32)
        elif ctype == "jump":
            if len(arr) >= 1:
                arr[0] += 150.0 * severity
            if len(arr) >= 3:
                arr[2] += 80.0 * severity

    def extract_descriptor(
        self,
        sample_tensors: Dict[str, np.ndarray],
        spec: ModalitySpec,
    ) -> Tuple[List[float], List[float], float, float, Dict[str, Any]]:
        vec = np.nan_to_num(sample_tensors[spec.tensor_key], nan=0.0)
        if bool(spec.config.get("kinematic_gps", True)) and len(vec) >= 3:
            spd = float(abs(vec[2]))
            motion = round(float(np.clip(spd / 20.0, 0.0, 1.0)), 4)
            act = motion
            hdg = float(vec[3]) if len(vec) >= 4 else 0.0
            e_bias = max(0.2, 0.5 + 0.4 * math.sin(hdg))
            w_bias = max(0.2, 0.5 - 0.4 * math.sin(hdg))
            quad = _norm_quad([w_bias * motion, e_bias * motion, 0.5 * motion, 0.5 * motion])
            rng3 = [0.4, 0.4, 0.2]
            summary = {"speed_mps": round(spd, 2), "heading_rad": round(hdg, 3)}
            return quad, rng3, act, motion, summary
        mag = round(float(np.clip(np.linalg.norm(vec) / max(1.0, len(vec) * 5.0), 0.0, 1.0)), 4)
        channels = list(spec.channels) if spec.channels else [f"v{i}" for i in range(len(vec))]
        summary = {channels[i]: round(float(vec[i]), 3) for i in range(min(len(channels), len(vec), 4))}
        return [mag, mag, mag, mag], [0.4, 0.4, 0.2], mag, mag, summary

    def render_preview(
        self,
        sample_tensors: Dict[str, np.ndarray],
        spec: ModalitySpec,
        max_points: int = 2048,
    ) -> Tuple[str, Any]:
        del max_points
        arr = np.nan_to_num(sample_tensors[spec.tensor_key], nan=0.0, posinf=0.0, neginf=0.0)
        channels = list(spec.channels) if spec.channels else [f"v{i}" for i in range(len(arr))]
        return "application/json", {
            "modality": spec.sensor_id,
            "viewer_kind": "scalar_vector",
            "channels": channels,
            "vector": [round(float(v), 4) for v in arr],
        }

    def dummy_batch_tensors(
        self,
        model_cfg: Dict[str, Any],
        device: torch.device,
        spec: ModalitySpec,
    ) -> Dict[str, torch.Tensor]:
        del model_cfg
        return {spec.tensor_key: torch.zeros((1, self._dim(spec)), dtype=torch.float32, device=device)}


class ModalityHandlerRegistry:
    """Extensible strategy registry mapping handler_type strings to ModalityHandler instances."""

    def __init__(self) -> None:
        self._handlers: Dict[str, ModalityHandler] = {}
        self.register(Image2DHandler())
        self.register(PointCloud4DHandler())
        self.register(Timeseries1DHandler())
        self.register(VectorTelemetryHandler())

    def register(self, handler: ModalityHandler, *, aliases: Sequence[str] = ()) -> None:
        self._handlers[handler.handler_type] = handler
        for alias in aliases:
            self._handlers[alias] = handler

    def get(self, handler_type: str) -> ModalityHandler:
        key = str(handler_type).strip().lower()
        if key not in self._handlers:
            raise KeyError(f"Unsupported modality handler_type '{handler_type}'. Registered: {sorted(self._handlers)}")
        return self._handlers[key]

    def registered_types(self) -> List[str]:
        return sorted(self._handlers.keys())


_DEFAULT_MODALITY_REGISTRY = ModalityHandlerRegistry()


def get_default_modality_registry() -> ModalityHandlerRegistry:
    return _DEFAULT_MODALITY_REGISTRY
