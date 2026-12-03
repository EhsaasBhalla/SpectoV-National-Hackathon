"""Cross-modal missing-sensor feature reconstruction, temporal fusion, and revalidation comparison."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from infera_core.constants import SENSOR_DISPLAY_NAMES, SENSOR_ORDER


# Physical cross-modal coupling priors (0 = unrelated, 1 = strong direct structural coupling).
_CROSS_MODAL_COUPLING: Dict[str, Dict[str, float]] = {
    "rgb": {"thermal": 0.92, "lidar": 0.88, "radar_cmht": 0.68, "imu": 0.25, "gps": 0.22},
    "thermal": {"rgb": 0.92, "lidar": 0.80, "radar_cmht": 0.62, "imu": 0.20, "gps": 0.18},
    "lidar": {"radar_cmht": 0.90, "rgb": 0.84, "thermal": 0.78, "imu": 0.28, "gps": 0.26},
    "radar_cmht": {"lidar": 0.90, "thermal": 0.65, "rgb": 0.68, "gps": 0.55, "imu": 0.45},
    "imu": {"gps": 0.88, "lidar": 0.42, "rgb": 0.35, "radar_cmht": 0.35, "thermal": 0.22},
    "gps": {"imu": 0.88, "radar_cmht": 0.52, "lidar": 0.35, "rgb": 0.25, "thermal": 0.18},
}

_LOST_INFORMATION_MAP: Dict[str, str] = {
    "rgb": "Color contrast, lane markings, fine visual contours, and traffic semantic textures",
    "thermal": "Long-wave heat signatures in darkness, fog, glare, and low-contrast silhouettes",
    "lidar": "High-precision 3D distance geometry, object point density, and vertical height profiles",
    "radar_cmht": "All-weather mmWave radial velocity (Doppler) and long-range metallic target returns",
    "imu": "High-rate inertial acceleration, pitch/roll dynamics, and angular yaw-rate shifts",
    "gps": "Global planar displacement, ground speed reference, and coarse heading trajectory",
}

_LIMITATIONS_MAP: Dict[str, str] = {
    "rgb": "Fine visual color, traffic light hues, signage text, and lane markings cannot be directly observed without RGB.",
    "thermal": "Absolute surface temperature deltas and dark-clothing thermal heat signatures remain approximate without IR.",
    "lidar": "Sub-meter 3D bounding contours and exact vertical elevation remain inferred estimates without LiDAR.",
    "radar_cmht": "Exact instantaneous Doppler velocity of distant oncoming targets is approximated without Radar.",
    "imu": "High-frequency micro-vibration and slip dynamics are coarse estimates without direct IMU samples.",
    "gps": "Absolute geo-referenced coordinates and multi-second drift cannot be pinned without GNSS lock.",
}

_QUAD_LABELS: Tuple[str, ...] = ("NW", "NE", "SW", "SE")
_RANGE_LABELS: Tuple[str, ...] = ("Near (<15m)", "Mid (15-30m)", "Far (>30m)")


def _safe_mean_prob(probs: Optional[np.ndarray]) -> float:
    if probs is None or probs.size == 0:
        return 0.0
    # probs shape: (num_classes, num_buckets); index 0 is count bucket "0" -> P(present) = 1 - P(0)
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


def _points_to_quad_and_range(pts: np.ndarray, mask: np.ndarray) -> Tuple[List[float], List[float], float, float]:
    """Project 3D point cloud (x, y, z, feat) into normalized 2x2 azimuth/elevation quadrants + 3 range bins."""
    valid = mask > 0.5
    p = pts[valid]
    if len(p) == 0:
        return [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0, 0.0
    fin = np.isfinite(p).all(axis=1)
    p = p[fin]
    if len(p) == 0:
        return [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.0, 0.0

    x = p[:, 0]
    y = p[:, 1]
    z = p[:, 2]
    dist = np.linalg.norm(p[:, :3], axis=1)

    # Quadrant mapping: West (x < 0) vs East (x >= 0), Upper/North (y >= 0 or z >= 0) vs Lower/South
    nw = float(((x < 0.0) & (y >= 0.0)).sum())
    ne = float(((x >= 0.0) & (y >= 0.0)).sum())
    sw = float(((x < 0.0) & (y < 0.0)).sum())
    se = float(((x >= 0.0) & (y < 0.0)).sum())
    quad = _norm_quad([nw, ne, sw, se])

    near = float((dist < 15.0).sum())
    mid = float(((dist >= 15.0) & (dist < 30.0)).sum())
    far = float((dist >= 30.0).sum())
    rng3 = _norm_simplex3([near, mid, far])

    density = float(np.clip(len(p) / max(float(len(mask)), 1.0), 0.0, 1.0))
    spread = float(np.clip(p[:, :3].std() / 15.0, 0.0, 1.0)) if len(p) > 2 else 0.0
    return quad, rng3, round(density, 4), round(spread, 4)


def _image_to_quad(img: np.ndarray, is_thermal: bool = False) -> Tuple[List[float], float, float]:
    """Compute normalized 2x2 spatial gradient / thermal-excess quadrant scores from (C, H, W) tensor."""
    clean = np.nan_to_num(img, nan=0.0).astype(np.float32)
    plane = clean.mean(axis=0) if clean.ndim == 3 else clean
    h, w = plane.shape[:2]
    if h < 4 or w < 4:
        return [0.0, 0.0, 0.0, 0.0], 0.0, 0.0
    mh, mw = h // 2, w // 2
    gx = np.abs(np.diff(plane, axis=1, prepend=plane[:, :1]))
    gy = np.abs(np.diff(plane, axis=0, prepend=plane[:1, :]))
    edge = gx + gy
    if is_thermal:
        med = float(np.median(plane))
        act = np.maximum(0.0, plane - med) * 0.65 + edge * 0.35
    else:
        act = edge * 0.75 + np.abs(plane - float(plane.mean())) * 0.25

    quads = [
        float(act[:mh, :mw].mean()),
        float(act[:mh, mw:].mean()),
        float(act[mh:, :mw].mean()),
        float(act[mh:, mw:].mean()),
    ]
    activity_scalar = round(float(np.clip(act.mean() * 4.0, 0.0, 1.0)), 4)
    contrast_scalar = round(float(np.clip(plane.std() * 3.0, 0.0, 1.0)), 4)
    return _norm_quad(quads), activity_scalar, contrast_scalar


def extract_sensor_descriptors(
    tensors: Dict[str, np.ndarray],
    health_info: Dict[str, Dict[str, Any]],
    branch_cal_probs: Dict[str, np.ndarray],
    proj_embs: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Extract real, directly comparable physical + latent feature descriptors for each modality.
    Used both to ground surviving evidence and to revalidate newly restored streams.
    """
    proj_embs = proj_embs or {}
    out: Dict[str, Dict[str, Any]] = {}

    for s in SENSOR_ORDER:
        h = health_info.get(s, {})
        avail = bool(h.get("available", False))
        q = float(h.get("quality", 0.0))
        b_probs = branch_cal_probs.get(s)
        presence = round(_safe_mean_prob(b_probs), 4)
        emb = proj_embs.get(s)
        emb_norm = round(float(np.linalg.norm(emb)), 4) if emb is not None else 0.0

        if not avail or q <= 0.0:
            out[s] = {
                "sensor_id": s,
                "observed": False,
                "spatial_map_2x2": [0.0, 0.0, 0.0, 0.0],
                "range_profile_3": [0.0, 0.0, 0.0],
                "activity_scalar": 0.0,
                "motion_scalar": 0.0,
                "presence_prior": 0.0,
                "latent_norm": 0.0,
                "summary_metrics": {},
            }
            continue

        if s == "rgb":
            quad, act, ctr = _image_to_quad(tensors["rgb"], is_thermal=False)
            lum = round(float(np.clip(np.nan_to_num(tensors["rgb"]).mean(), 0.0, 1.0)), 4)
            rng3 = [quad[2] * 0.5 + quad[3] * 0.5, act, lum * 0.5]
            motion = round(float(act * 0.6), 4)
            summary = {"edge_activity": act, "contrast": ctr, "luminance_mean": lum}
        elif s == "thermal":
            quad, act, ctr = _image_to_quad(tensors["thermal"], is_thermal=True)
            peak = round(float(np.clip(np.nan_to_num(tensors["thermal"]).max(), 0.0, 1.0)), 4)
            rng3 = [quad[2] * 0.5 + quad[3] * 0.5, act, ctr * 0.5]
            motion = round(float(act * 0.5), 4)
            summary = {"hotspot_energy": act, "thermal_contrast": ctr, "peak_intensity": peak}
        elif s == "lidar":
            quad, rng3, density, spread = _points_to_quad_and_range(tensors["lidar_pts"], tensors["lidar_mask"])
            act = round(float(np.clip(0.55 * density + 0.45 * spread, 0.0, 1.0)), 4)
            motion = round(float(spread * 0.5), 4)
            summary = {"point_density": density, "spatial_spread": spread}
        elif s == "radar_cmht":
            quad, rng3, density, spread = _points_to_quad_and_range(tensors["radar_pts"], tensors["radar_mask"])
            valid = tensors["radar_mask"] > 0.5
            pts = tensors["radar_pts"][valid]
            doppler = float(np.clip(np.nan_to_num(pts[:, 3]).std() / 10.0, 0.0, 1.0)) if len(pts) > 1 else 0.0
            act = round(float(np.clip(0.5 * density + 0.5 * doppler, 0.0, 1.0)), 4)
            motion = round(float(doppler), 4)
            summary = {"target_density": density, "doppler_spread": round(doppler, 4)}
        elif s == "imu":
            imu = np.nan_to_num(tensors["imu_seq"], nan=0.0)
            acc_std = float(np.clip(imu[:, :3].std() / 2.0, 0.0, 1.0)) if len(imu) > 1 else 0.0
            gyr_mag = float(np.clip(np.abs(imu[:, 3:]).mean() / 1.5, 0.0, 1.0)) if len(imu) > 0 else 0.0
            motion = round(float(np.clip(0.6 * acc_std + 0.4 * gyr_mag, 0.0, 1.0)), 4)
            act = motion
            quad = [motion, motion, motion, motion]
            rng3 = [0.3333, 0.3333, 0.3334]
            summary = {"accel_dynamics": round(acc_std, 4), "gyro_rate": round(gyr_mag, 4)}
        else:
            gps = np.nan_to_num(tensors["gps_vec"], nan=0.0)
            spd = float(abs(gps[2])) if len(gps) >= 3 else 0.0
            motion = round(float(np.clip(spd / 20.0, 0.0, 1.0)), 4)
            act = motion
            hdg = float(gps[3]) if len(gps) >= 4 else 0.0
            # Forward heading vector bias across quadrants
            e_bias = max(0.2, 0.5 + 0.4 * math.sin(hdg))
            w_bias = max(0.2, 0.5 - 0.4 * math.sin(hdg))
            quad = _norm_quad([w_bias * motion, e_bias * motion, 0.5 * motion, 0.5 * motion])
            rng3 = [0.4, 0.4, 0.2]
            summary = {"speed_mps": round(spd, 2), "heading_rad": round(hdg, 3)}

        out[s] = {
            "sensor_id": s,
            "observed": True,
            "spatial_map_2x2": quad,
            "range_profile_3": [round(float(v), 4) for v in rng3],
            "activity_scalar": act,
            "motion_scalar": motion,
            "presence_prior": presence,
            "latent_norm": emb_norm,
            "summary_metrics": summary,
        }
    return out


def compare_reconstructed_to_observed(
    reconstructed_entry: Dict[str, Any],
    observed_desc: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare previously reconstructed representation against newly restored physical sensor data."""
    rep = reconstructed_entry.get("reconstructed_representation") or {}
    rec_vec = np.asarray(
        list(rep.get("spatial_map_2x2") or [0.0, 0.0, 0.0, 0.0])
        + list(rep.get("range_profile_3") or [0.0, 0.0, 0.0])
        + [float(rep.get("activity_scalar", 0.0)), float(rep.get("motion_scalar", 0.0))],
        dtype=np.float32,
    )
    obs_vec = np.asarray(
        list(observed_desc.get("spatial_map_2x2") or [0.0, 0.0, 0.0, 0.0])
        + list(observed_desc.get("range_profile_3") or [0.0, 0.0, 0.0])
        + [float(observed_desc.get("activity_scalar", 0.0)), float(observed_desc.get("motion_scalar", 0.0))],
        dtype=np.float32,
    )

    mae = float(np.mean(np.abs(rec_vec - obs_vec)))
    nr = float(np.linalg.norm(rec_vec))
    no = float(np.linalg.norm(obs_vec))
    if nr > 1e-6 and no > 1e-6:
        cos_sim = float(np.clip(np.dot(rec_vec, obs_vec) / (nr * no), 0.0, 1.0))
    else:
        cos_sim = 1.0 if mae < 0.05 else 0.0

    # Combined agreement weights directional structure + inverse MAE error
    agreement = round(float(np.clip(0.6 * cos_sim + 0.4 * max(0.0, 1.0 - mae * 2.0), 0.0, 1.0)), 4)
    presence_diff = round(
        abs(float(rep.get("presence_prior", 0.0)) - float(observed_desc.get("presence_prior", 0.0))),
        4,
    )
    activity_delta = round(
        float(observed_desc.get("activity_scalar", 0.0)) - float(rep.get("activity_scalar", 0.0)),
        4,
    )
    validated = bool(agreement >= 0.50 and mae <= 0.38)
    recalibration_gain = round(float(np.clip(0.75 + 0.50 * (agreement - 0.5), 0.70, 1.15)), 4)

    return {
        "sensor_id": observed_desc["sensor_id"],
        "sensor_label": SENSOR_DISPLAY_NAMES.get(observed_desc["sensor_id"], observed_desc["sensor_id"]),
        "information_state": "REVALIDATED",
        "validated": validated,
        "pattern_agreement": agreement,
        "cosine_similarity": round(cos_sim, 4),
        "reconstruction_mae": round(mae, 4),
        "presence_delta": presence_diff,
        "activity_delta": activity_delta,
        "recalibration_gain": recalibration_gain,
        "prior_reconstructed": rep,
        "newly_observed": {
            "spatial_map_2x2": observed_desc.get("spatial_map_2x2", []),
            "range_profile_3": observed_desc.get("range_profile_3", []),
            "activity_scalar": observed_desc.get("activity_scalar", 0.0),
            "motion_scalar": observed_desc.get("motion_scalar", 0.0),
            "presence_prior": observed_desc.get("presence_prior", 0.0),
        },
        "summary": (
            f"{SENSOR_DISPLAY_NAMES.get(observed_desc['sensor_id'], observed_desc['sensor_id'])} restored and revalidated: "
            f"{round(agreement * 100)}% agreement (MAE {mae:.3f}) vs. temporary reconstruction; "
            f"recalibration gain set to {recalibration_gain:.2f}x."
        ),
    }


def reconstruct_missing_modalities(
    descriptors: Dict[str, Dict[str, Any]],
    health_info: Dict[str, Dict[str, Any]],
    alphas: np.ndarray,
    cal_probs: np.ndarray,
    has_evidence: bool,
    history_snapshots: Optional[Sequence[Dict[str, Any]]] = None,
    calibration_residuals: Optional[Dict[str, Dict[str, Any]]] = None,
    timestamp: float = 0.0,
) -> Dict[str, Any]:
    """
    Dynamically reconstruct temporary representations for missing or degraded modalities
    by fusing surviving physical/neural evidence with decayed temporal historical context.
    Explicitly emits UNCERTAIN when surviving evidence + history are insufficient.
    """
    history_snapshots = list(history_snapshots or [])
    calibration_residuals = calibration_residuals or {}
    fused_presence = round(_safe_mean_prob(cal_probs), 4)

    healthy_sources: List[str] = []
    degraded_sources: List[str] = []
    unavailable_sources: List[str] = []
    for s in SENSOR_ORDER:
        h = health_info.get(s, {})
        st = str(h.get("state", "UNKNOWN")).upper()
        if not h.get("available", False) or st in ("MISSING", "MALFORMED", "STALE", "UNSYNCED", "UNKNOWN"):
            unavailable_sources.append(s)
        elif st in ("DEGRADED", "RECOVERING"):
            degraded_sources.append(s)
        else:
            healthy_sources.append(s)

    target_sensors = [s for s in SENSOR_ORDER if s in unavailable_sources or s in degraded_sources]
    reconstructed_modalities: Dict[str, Dict[str, Any]] = {}

    for target in target_sensors:
        h_target = health_info.get(target, {})
        target_state = str(h_target.get("state", "MISSING")).upper()
        couplings = _CROSS_MODAL_COUPLING.get(target, {})

        # Step A: Score surviving sources by (gate_weight + quality) * physical coupling
        surv_weights: Dict[str, float] = {}
        for idx, src in enumerate(SENSOR_ORDER):
            if src == target:
                continue
            hs = health_info.get(src, {})
            if not hs.get("available", False):
                continue
            src_desc = descriptors.get(src, {})
            if not src_desc.get("observed", False):
                continue
            coup = couplings.get(src, 0.25)
            eff = (0.65 * float(alphas[idx]) + 0.35 * float(hs.get("quality", 0.0))) * coup
            if eff > 0.01:
                surv_weights[src] = eff

        # Step B: Look up latest valid historical observation for `target` cleanly
        hist_entry: Optional[Dict[str, Any]] = None
        hist_age_steps = 0
        for age_idx, snap in enumerate(reversed(history_snapshots), start=1):
            obs_map = snap.get("descriptors") or {}
            cand = obs_map.get(target)
            if cand and cand.get("observed"):
                hist_entry = {
                    "sample_id": snap.get("sample_id"),
                    "timestamp": snap.get("timestamp"),
                    "descriptor": cand,
                    "age_steps": age_idx,
                }
                hist_age_steps = age_idx
                break

        # Detect whether scene context changed strongly since historical observation (attenuate stale history)
        hist_decay = 0.0
        if hist_entry is not None:
            raw_decay = math.exp(-float(hist_age_steps) / 4.0)
            snap_match = history_snapshots[-hist_age_steps] if hist_age_steps <= len(history_snapshots) else {}
            prev_descs = snap_match.get("descriptors") or {}
            shift_vals = []
            for src in surv_weights:
                if prev_descs.get(src, {}).get("observed"):
                    shift_vals.append(
                        abs(float(descriptors[src].get("activity_scalar", 0.0)) - float(prev_descs[src].get("activity_scalar", 0.0)))
                    )
            scene_shift = float(np.mean(shift_vals)) if shift_vals else 0.0
            hist_decay = round(float(raw_decay * max(0.25, 1.0 - 1.5 * scene_shift)), 4)

        surv_total = sum(surv_weights.values())
        hist_weight_raw = 0.35 * hist_decay if hist_entry is not None else 0.0
        denom = surv_total + hist_weight_raw

        if not has_evidence or denom <= 1e-4:
            reconstructed_modalities[target] = {
                "sensor_id": target,
                "sensor_label": SENSOR_DISPLAY_NAMES.get(target, target),
                "failure_state": target_state,
                "information_state": "UNCERTAIN",
                "reconstructable": False,
                "what_was_lost": _LOST_INFORMATION_MAP.get(target, "Direct sensor telemetry"),
                "why_inferred": (
                    f"{SENSOR_DISPLAY_NAMES.get(target, target)} is {target_state}, and no reliable surviving "
                    f"cross-modal evidence or fresh historical context remains to constrain reconstruction."
                ),
                "contributor_weights": {},
                "historical_context": {"used": False, "frames_ago": None, "sample_id": None, "weight": 0.0},
                "reconstructed_representation": None,
                "reconstruction_confidence": 0.0,
                "uncertainty": 1.0,
                "timestamp": round(float(timestamp), 3),
                "limitations": _LIMITATIONS_MAP.get(target, "Direct measurement unavailable."),
            }
            continue

        # Build weighted reconstructed physical descriptor from surviving sensors + history
        quad_acc = np.zeros(4, dtype=np.float32)
        rng_acc = np.zeros(3, dtype=np.float32)
        act_acc = 0.0
        mot_acc = 0.0
        pres_acc = 0.0
        contributor_pcts: Dict[str, float] = {}
        cross_modal_preds: List[float] = []

        for src, w in sorted(surv_weights.items(), key=lambda kv: -kv[1]):
            nw = w / denom
            contributor_pcts[src] = round(nw, 4)
            sd = descriptors[src]
            q_vec = np.asarray(sd.get("spatial_map_2x2") or [0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            r_vec = np.asarray(sd.get("range_profile_3") or [0.33, 0.33, 0.34], dtype=np.float32)
            quad_acc += nw * q_vec
            rng_acc += nw * r_vec
            act_acc += nw * float(sd.get("activity_scalar", 0.0))
            mot_acc += nw * float(sd.get("motion_scalar", 0.0))
            pres_src = float(sd.get("presence_prior", fused_presence))
            pres_acc += nw * pres_src
            cross_modal_preds.append(float(sd.get("activity_scalar", 0.0)))

        hist_pct = 0.0
        if hist_entry is not None and hist_weight_raw > 0.0:
            hist_pct = round(hist_weight_raw / denom, 4)
            hd = hist_entry["descriptor"]
            quad_acc += hist_pct * np.asarray(hd.get("spatial_map_2x2") or [0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            rng_acc += hist_pct * np.asarray(hd.get("range_profile_3") or [0.33, 0.33, 0.34], dtype=np.float32)
            act_acc += hist_pct * float(hd.get("activity_scalar", 0.0))
            mot_acc += hist_pct * float(hd.get("motion_scalar", 0.0))
            pres_acc += hist_pct * float(hd.get("presence_prior", fused_presence))

        # Apply historical revalidation gain adjustment if learned cleanly for this sensor
        cal_gain = float(calibration_residuals.get(target, {}).get("recalibration_gain", 1.0))
        act_adj = round(float(np.clip(act_acc * cal_gain, 0.0, 1.0)), 4)

        # Quantify honest reconstruction confidence: depends on strong coupling coverage + agreement across contributors
        max_possible = sum(_CROSS_MODAL_COUPLING.get(target, {}).values()) * 0.45
        coverage_score = min(1.0, surv_total / max(max_possible, 0.35))
        disagreement = float(np.std(cross_modal_preds)) if len(cross_modal_preds) > 1 else 0.15
        cal_penalty = min(0.25, float(calibration_residuals.get(target, {}).get("ema_error", 0.0)) * 0.5)
        raw_conf = 0.65 * coverage_score + 0.25 * max(0.0, 1.0 - disagreement * 2.5) + 0.10 * hist_decay - cal_penalty
        if target in degraded_sources:
            # Slightly higher confidence when degraded physical stream still corroborates weakly
            raw_conf = min(0.95, raw_conf + 0.12 * float(h_target.get("quality", 0.0)))
        conf = round(float(np.clip(raw_conf, 0.05, 0.94)), 4)
        rec_unc = round(1.0 - conf, 4)

        # Require sufficient cross-modal evidence; auxiliary-only guesses stay UNCERTAIN!
        strong_predictors = sum(1 for src in surv_weights if couplings.get(src, 0.0) >= 0.55)
        info_state = "INFERRED" if (conf >= 0.42 and (strong_predictors >= 1 or surv_total >= 0.30)) else "UNCERTAIN"

        rec_quad = _norm_quad(quad_acc.tolist())
        rec_rng3 = _norm_simplex3(rng_acc.tolist())

        reconstructed_modalities[target] = {
            "sensor_id": target,
            "sensor_label": SENSOR_DISPLAY_NAMES.get(target, target),
            "failure_state": target_state,
            "information_state": info_state,
            "reconstructable": info_state == "INFERRED",
            "what_was_lost": _LOST_INFORMATION_MAP.get(target, "Direct sensor measurements"),
            "why_inferred": (
                f"Reconstructed temporary {SENSOR_DISPLAY_NAMES.get(target, target)} spatial & scene estimate using "
                + ", ".join(
                    f"{SENSOR_DISPLAY_NAMES.get(k, k)} ({round(v * 100)}%)"
                    for k, v in contributor_pcts.items()
                )
                + (
                    f" + frame memory t-{hist_age_steps} ({round(hist_pct * 100)}%)"
                    if hist_entry is not None and hist_pct > 0.01
                    else ""
                )
                + "."
            ),
            "contributor_weights": contributor_pcts,
            "historical_context": {
                "used": bool(hist_entry is not None and hist_pct > 0.0),
                "frames_ago": hist_age_steps if hist_entry is not None else None,
                "sample_id": hist_entry.get("sample_id") if hist_entry else None,
                "decay_factor": hist_decay,
                "weight": hist_pct,
            },
            "reconstructed_representation": {
                "kind": "spatial_grid_and_range_proxy",
                "quad_labels": list(_QUAD_LABELS),
                "spatial_map_2x2": rec_quad,
                "range_labels": list(_RANGE_LABELS),
                "range_profile_3": rec_rng3,
                "activity_scalar": act_adj,
                "motion_scalar": round(float(np.clip(mot_acc, 0.0, 1.0)), 4),
                "presence_prior": round(float(np.clip(pres_acc, 0.0, 1.0)), 4),
                "recalibration_gain_applied": round(cal_gain, 4),
            },
            "reconstruction_confidence": conf,
            "uncertainty": rec_unc,
            "timestamp": round(float(timestamp), 3),
            "limitations": _LIMITATIONS_MAP.get(target, "Temporary cross-modal proxy."),
        }

    return {
        "has_reconstruction": len(reconstructed_modalities) > 0,
        "healthy_modalities": healthy_sources,
        "degraded_modalities": degraded_sources,
        "unavailable_modalities": unavailable_sources,
        "history_frames_available": len(history_snapshots),
        "reconstructed_modalities": reconstructed_modalities,
    }
