"""Runtime sensor health engine, seeded corruption generator, and recovery state machine."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np
from PIL import Image, ImageFilter

from infera_core.constants import SENSOR_ORDER


def _laplacian_variance(img: np.ndarray) -> float:
    """Compute 3x3 4-neighbor Laplacian variance on CHW/HW float image scaled to [0, 255]."""
    gray = (img.mean(axis=0) if img.ndim == 3 else img).astype(np.float32) * 255.0
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    return float(np.var(lap))


def _is_frozen_tensor(cur_arr: np.ndarray, prev_arr: Optional[np.ndarray], tol: float = 1e-6) -> bool:
    """Return True if current frame/scan is bit-identical relative to previous sample."""
    if prev_arr is None or cur_arr.shape != prev_arr.shape:
        return False
    fin = np.isfinite(cur_arr) & np.isfinite(prev_arr)
    if not fin.any():
        return False
    return float(np.max(np.abs(cur_arr[fin] - prev_arr[fin]))) < tol


def _assess_ego_motion(sample_tensors: Dict[str, Any]) -> str:
    """Infer coarse ego vehicle motion from raw GPS speed / IMU spread cleanly before normalization."""
    try:
        gps = sample_tensors.get("gps_vec")
        if gps is not None and len(gps) >= 3 and np.isfinite(gps[2]):
            if abs(float(gps[2])) > 0.3:
                return "ego_moving"
        imu = sample_tensors.get("imu_seq")
        if imu is not None and np.isfinite(imu).all() and len(imu) >= 2:
            if float(imu.std(axis=0).max()) > 0.08:
                return "ego_moving"
            return "ego_stationary"
    except Exception:
        return "unknown"
    return "unknown"


def compute_sensor_health_and_quality(
    sample_tensors: Dict[str, Any],
    elig_row: Dict[str, Any],
    health_cfg: Dict[str, Any],
    forced_unavailable: Optional[Dict[str, bool]] = None,
    prev_tensors: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate per-sensor availability, health state, quality q_m, and health feature vector
    strictly before dataset normalization is applied.
    """
    forced_unavailable = forced_unavailable or {}
    out: Dict[str, Dict[str, Any]] = {}
    max_ages = health_cfg["max_age_ms"]
    min_img_std = float(health_cfg.get("min_image_std", 2.0))
    min_lap_var = float(health_cfg.get("min_laplacian_var", 8.0))
    min_pt_ratio = float(health_cfg.get("min_point_count_ratio", 0.15))
    deg_enter_q = float(health_cfg.get("degraded_enter_quality", 0.45))
    motion_context = _assess_ego_motion(sample_tensors)

    for s in SENSOR_ORDER:
        sync_grade = str(elig_row.get(f"{s}_sync_grade", "MISSING")).upper()
        raw_delta = elig_row.get(f"{s}_delta_ms")
        delta_ms = float(raw_delta) if raw_delta is not None and np.isfinite(float(raw_delta)) else 1e6
        raw_elig = bool(elig_row.get(f"{s}_eligible", False))

        if forced_unavailable.get(s, False) or sync_grade == "MISSING":
            out[s] = {
                "state": "MISSING",
                "available": False,
                "synchrony_grade": "MISSING",
                "delta_ms": None,
                "quality": 0.0,
                "reason": "missing",
                "health_feats": np.zeros(4, np.float32),
            }
            continue
        if sync_grade == "UNSAFE" or not raw_elig:
            out[s] = {
                "state": "UNSYNCED",
                "available": False,
                "synchrony_grade": sync_grade,
                "delta_ms": delta_ms if delta_ms < 1e6 else None,
                "quality": 0.0,
                "reason": "unsynced",
                "health_feats": np.array([0.0, min(delta_ms / 200.0, 5.0), 0.0, 0.0], np.float32),
            }
            continue
        if delta_ms > float(max_ages.get(s, 500.0)):
            out[s] = {
                "state": "STALE",
                "available": False,
                "synchrony_grade": sync_grade,
                "delta_ms": delta_ms,
                "quality": 0.0,
                "reason": "stale",
                "health_feats": np.array([0.0, min(delta_ms / 200.0, 5.0), 0.0, 0.0], np.float32),
            }
            continue

        quality = 1.0
        finite_frac = 1.0
        extra_stat = 1.0
        malformed_reason: Optional[str] = None
        degraded_reason: Optional[str] = None

        if s == "rgb":
            img = sample_tensors["rgb"]
            finite_frac = float(np.isfinite(img).mean())
            clean_img = np.nan_to_num(img, nan=0.0)
            std = float(clean_img.std()) * 255.0
            lap_var = _laplacian_variance(clean_img)
            clip_frac = float(((clean_img <= 0.01) | (clean_img >= 0.99)).mean())
            gx = float(np.abs(np.diff(clean_img.mean(axis=0), axis=1)).mean()) * 255.0
            blur_factor = min(lap_var / max(min_lap_var * 2.5, 1.0), 1.0)
            quality = float(np.clip(finite_frac * (1.0 - 0.6 * clip_frac) * min(std / 20.0, 1.0) * min(gx / 4.0, 1.0) * blur_factor, 0.0, 1.0))
            if lap_var < min_lap_var or std < min_img_std:
                quality = min(quality, deg_enter_q * 0.8)
                degraded_reason = "blur_or_flat"
            if prev_tensors is not None and _is_frozen_tensor(img, prev_tensors.get("rgb")):
                malformed_reason = "frozen_frame"
            extra_stat = float(min(lap_var / 100.0, 1.0))
        elif s == "thermal":
            img = sample_tensors["thermal"]
            finite_frac = float(np.isfinite(img).mean())
            clean_img = np.nan_to_num(img, nan=0.0)
            std = float(clean_img.std()) * 255.0
            lap_var = _laplacian_variance(clean_img)
            th_min_lap = min_lap_var * 0.5
            sat_frac = float(((clean_img <= 0.01) | (clean_img >= 0.99)).mean())
            blur_factor = min(lap_var / max(th_min_lap * 2.0, 1.0), 1.0)
            quality = float(np.clip(finite_frac * (1.0 - 0.5 * sat_frac) * min(std / 12.0, 1.0) * blur_factor, 0.0, 1.0))
            if std < min_img_std or lap_var < th_min_lap:
                quality = min(quality, deg_enter_q * 0.8)
                degraded_reason = "contrast_or_blur"
            if prev_tensors is not None and _is_frozen_tensor(img, prev_tensors.get("thermal")):
                malformed_reason = "frozen_frame"
            extra_stat = float(min(std / 30.0, 1.0))
        elif s == "lidar":
            pts = sample_tensors["lidar_pts"]
            pm = sample_tensors["lidar_mask"] > 0.5
            valid_pts = pts[pm]
            finite_frac = float(np.isfinite(valid_pts).mean()) if len(valid_pts) > 0 else 0.0
            fin_pts = valid_pts[np.isfinite(valid_pts).all(axis=1)] if len(valid_pts) > 0 else np.zeros((0, 4), np.float32)
            count_ratio = float(pm.mean())
            spread = float(fin_pts[:, :3].std()) if len(fin_pts) > 2 else 0.0
            quality = float(np.clip(finite_frac * min(count_ratio / 0.5, 1.0) * min(spread / 2.0, 1.0), 0.0, 1.0))
            if count_ratio < min_pt_ratio:
                quality = min(quality, deg_enter_q * 0.8)
                degraded_reason = "low_point_density"
            if prev_tensors is not None and pm.any() and _is_frozen_tensor(pts, prev_tensors.get("lidar_pts")):
                malformed_reason = "frozen_scan"
            extra_stat = count_ratio
        elif s == "radar_cmht":
            pts = sample_tensors["radar_pts"]
            pm = sample_tensors["radar_mask"] > 0.5
            finite_frac = float(np.isfinite(pts[pm]).mean()) if pm.any() else 1.0
            quality = float(np.clip(0.55 + 0.45 * float(pm.mean()), 0.0, 1.0)) if finite_frac > 0.9 else 0.0
            if prev_tensors is not None and pm.any() and _is_frozen_tensor(pts, prev_tensors.get("radar_pts")):
                malformed_reason = "frozen_scan"
            extra_stat = float(pm.mean())
        elif s == "imu":
            arr = sample_tensors["imu_seq"]
            finite_frac = float(np.isfinite(arr).mean())
            clean_arr = np.nan_to_num(arr, nan=0.0)
            if len(clean_arr) >= 2 and float(clean_arr.std(axis=0).max()) < 1e-5:
                malformed_reason = "frozen_imu"
            elif prev_tensors is not None and _is_frozen_tensor(arr, prev_tensors.get("imu_seq")):
                malformed_reason = "frozen_imu"
            quality = 0.85 * finite_frac
            extra_stat = finite_frac
        else:
            arr = sample_tensors["gps_vec"]
            finite_frac = float(np.isfinite(arr).mean())
            dx_abs = float(abs(arr[0])) if len(arr) >= 1 and np.isfinite(arr[0]) else 0.0
            dy_abs = float(abs(arr[1])) if len(arr) >= 2 and np.isfinite(arr[1]) else 0.0
            spd_abs = float(abs(arr[2])) if len(arr) >= 3 and np.isfinite(arr[2]) else 0.0
            prev_gps = prev_tensors.get("gps_vec") if prev_tensors is not None else None
            if prev_gps is not None and len(prev_gps) >= 2 and np.isfinite(prev_gps[:2]).all() and np.isfinite(arr[:2]).all():
                step_dx = float(abs(arr[0] - prev_gps[0]))
                step_dy = float(abs(arr[1] - prev_gps[1]))
                if spd_abs > 60.0 or step_dx > 100.0 or step_dy > 100.0:
                    malformed_reason = "gps_impossible_jump"
            else:
                # Guard local displacement spikes while permitting large global UTM coordinates (>10 km) without false alarms
                if spd_abs > 60.0 or (100.0 < dx_abs <= 10000.0) or (100.0 < dy_abs <= 10000.0):
                    malformed_reason = "gps_impossible_jump"
            quality = 0.85 * finite_frac
            extra_stat = finite_frac

        if finite_frac < float(health_cfg.get("min_finite_fraction", 0.85)) or malformed_reason is not None:
            state = "MALFORMED"
            avail = False
            quality = 0.0
            fault_reason = malformed_reason or "non_finite"
        elif quality < deg_enter_q:
            state = "DEGRADED"
            avail = True
            fault_reason = degraded_reason or "low_quality"
        else:
            state = "HEALTHY"
            avail = True
            fault_reason = "ok"

        is_freeze = bool(malformed_reason in ("frozen_frame", "frozen_scan", "frozen_imu"))
        cross_modal_contradiction = bool(is_freeze and motion_context == "ego_moving")
        hfeats = np.array([quality, min(delta_ms / 100.0, 5.0), finite_frac, extra_stat], dtype=np.float32)
        out[s] = {
            "state": state,
            "available": avail,
            "synchrony_grade": sync_grade,
            "delta_ms": delta_ms,
            "quality": round(quality, 4),
            "reason": fault_reason,
            "motion_context": motion_context,
            "cross_modal_contradiction": cross_modal_contradiction,
            "health_feats": hfeats,
        }
    return out


def apply_sensor_corruption(
    sample_tensors: Dict[str, Any],
    corruption_spec: Dict[str, Dict[str, Any]],
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Apply deterministic, non-destructive corruptions before sensor-health assessment."""
    rng = np.random.default_rng(seed)
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sample_tensors.items()}
    meta: Dict[str, Any] = {}

    for sensor, spec in corruption_spec.items():
        ctype = str(spec.get("type", "none")).lower()
        sev = max(1, min(3, int(spec.get("severity", 1))))
        meta[sensor] = {"type": ctype, "severity": sev}
        if ctype == "none":
            continue

        if sensor == "rgb":
            img = out["rgb"]
            if ctype == "blur":
                pil = Image.fromarray((np.clip(np.transpose(img, (1, 2, 0)), 0, 1) * 255).astype(np.uint8))
                pil = pil.filter(ImageFilter.GaussianBlur(radius=1.5 * sev))
                out["rgb"] = np.transpose(np.asarray(pil, np.float32) / 255.0, (2, 0, 1))
            elif ctype == "noise":
                out["rgb"] = np.clip(img + rng.normal(0.0, 0.08 * sev, size=img.shape).astype(np.float32), 0.0, 1.0)
            elif ctype == "exposure":
                out["rgb"] = np.clip(img * (0.35 ** sev if sev > 0 else 1.0), 0.0, 1.0)
            elif ctype == "occlusion":
                h, w = img.shape[1], img.shape[2]
                bh, bw = int(h * min(0.85, 0.25 * sev)), int(w * min(0.85, 0.25 * sev))
                y0, x0 = int(rng.integers(0, max(1, h - bh))), int(rng.integers(0, max(1, w - bw)))
                out["rgb"][:, y0:y0 + bh, x0:x0 + bw] = 0.0
        elif sensor == "thermal":
            img = out["thermal"]
            if ctype == "contrast_loss":
                mu = float(img.mean())
                alpha = max(0.02, 1.0 - 0.32 * sev)
                out["thermal"] = np.clip(mu + alpha * (img - mu), 0.0, 1.0)
            elif ctype == "saturation":
                out["thermal"] = np.clip(img + 0.25 * sev, 0.0, 1.0)
            elif ctype == "noise":
                out["thermal"] = np.clip(img + rng.normal(0.0, 0.08 * sev, size=img.shape).astype(np.float32), 0.0, 1.0)
        elif sensor in ("lidar", "radar_cmht"):
            pts_k = "lidar_pts" if sensor == "lidar" else "radar_pts"
            msk_k = "lidar_mask" if sensor == "lidar" else "radar_mask"
            if ctype == "point_dropout":
                keep_prob = max(0.05, 1.0 - 0.28 * sev)
                drop = rng.random(out[msk_k].shape) > keep_prob
                out[msk_k][drop] = 0.0
                out[pts_k][drop] = 0.0
            elif ctype == "jitter":
                out[pts_k][:, :3] += rng.normal(0.0, 0.25 * sev, size=out[pts_k][:, :3].shape).astype(np.float32)
            elif ctype == "range_truncation":
                max_r = max(5.0, 45.0 - 12.0 * sev)
                dist = np.linalg.norm(out[pts_k][:, :3], axis=1)
                kill = dist > max_r
                out[msk_k][kill] = 0.0
                out[pts_k][kill] = 0.0
        elif sensor == "imu":
            if ctype == "noise":
                out["imu_seq"] += rng.normal(0.0, 0.2 * sev, size=out["imu_seq"].shape).astype(np.float32)
            elif ctype == "frozen":
                out["imu_seq"][:] = out["imu_seq"][0:1]
        elif sensor == "gps":
            if ctype == "jitter":
                out["gps_vec"] += rng.normal(0.0, 1.5 * sev, size=out["gps_vec"].shape).astype(np.float32)
            elif ctype == "jump":
                out["gps_vec"][0] += 150.0 * sev
                out["gps_vec"][2] += 80.0 * sev
    return out, meta


class SensorRecoveryStateMachine:
    """Hysteresis state machine governing MISSING/DEGRADED -> RECOVERING -> HEALTHY."""

    def __init__(self, health_cfg: Dict[str, Any]):
        self.cfg = health_cfg
        self.prev_state: Dict[str, str] = {s: "UNKNOWN" for s in SENSOR_ORDER}
        self.good_streak: Dict[str, int] = {s: 0 for s in SENSOR_ORDER}
        self.bad_streak: Dict[str, int] = {s: 0 for s in SENSOR_ORDER}

    def step(self, instant_health: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        k_req = int(self.cfg["recovery_valid_samples_K"])
        n_deg = int(self.cfg["degraded_enter_windows_N"])
        exit_q = float(self.cfg["degraded_exit_quality"])
        out: Dict[str, Dict[str, Any]] = {}

        for s in SENSOR_ORDER:
            h = dict(instant_health[s])
            raw_state = h["state"]
            q = float(h["quality"])
            prev = self.prev_state[s]

            if raw_state in ("MALFORMED", "FROZEN", "STALE", "MISSING", "UNSYNCED"):
                self.good_streak[s] = 0
                self.bad_streak[s] += 1
                final_state = raw_state
                avail = False
                eff_q = 0.0
            elif raw_state == "DEGRADED" or (prev == "DEGRADED" and q < exit_q):
                self.good_streak[s] = 0
                self.bad_streak[s] += 1
                final_state = "DEGRADED" if (self.bad_streak[s] >= n_deg or prev == "DEGRADED") else "HEALTHY"
                avail = True
                eff_q = q
            else:
                self.bad_streak[s] = 0
                if prev in ("MISSING", "STALE", "MALFORMED", "FROZEN", "UNSYNCED", "DEGRADED", "RECOVERING"):
                    self.good_streak[s] += 1
                    if self.good_streak[s] < k_req:
                        final_state = "RECOVERING"
                        ramp = float(self.good_streak[s]) / float(k_req)
                        eff_q = round(q * ramp, 4)
                        avail = True
                    else:
                        final_state = "HEALTHY"
                        eff_q = q
                        avail = True
                else:
                    final_state = "HEALTHY"
                    eff_q = q
                    avail = True

            self.prev_state[s] = final_state
            h["state"] = final_state
            h["available"] = avail
            h["quality"] = eff_q
            out[s] = h
        return out
