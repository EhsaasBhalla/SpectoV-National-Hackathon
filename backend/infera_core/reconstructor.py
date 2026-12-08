"""Cross-modal missing-sensor feature reconstruction, temporal fusion, and revalidation comparison."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from infera_core.domains.pack import DomainPack
from infera_core.domains.registry import get_default_domain_registry
from infera_core.modalities.handlers import ModalityHandlerRegistry, get_default_modality_registry

_QUAD_LABELS: Tuple[str, ...] = ("NW", "NE", "SW", "SE")
_RANGE_LABELS: Tuple[str, ...] = ("Near (<15m)", "Mid (15-30m)", "Far (>30m)")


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


def _rounded_pct_ints(weights: Dict[str, float], history_weight: float = 0.0) -> Tuple[Dict[str, int], int]:
    """Largest-remainder integer apportionment so contributor + optional history percentages always sum to 100."""
    include_hist = history_weight > 0.01
    items: List[Tuple[str, float]] = [(k, max(0.0, float(v))) for k, v in weights.items()]
    if include_hist:
        items.append(("__history__", max(0.0, float(history_weight))))
    total = sum(v for _, v in items)
    if total <= 1e-9 or not items:
        return ({k: 0 for k in weights}, 0)
    scaled = [(k, (v / total) * 100.0) for k, v in items]
    floors = {k: int(math.floor(val)) for k, val in scaled}
    rem = 100 - sum(floors.values())
    if rem > 0:
        for k, _ in sorted(scaled, key=lambda kv: -(kv[1] - math.floor(kv[1])))[:rem]:
            floors[k] += 1
    hist_int = floors.pop("__history__", 0) if include_hist else 0
    return ({k: floors[k] for k in weights}, hist_int)


def extract_sensor_descriptors(
    tensors: Dict[str, np.ndarray],
    health_info: Dict[str, Dict[str, Any]],
    branch_cal_probs: Dict[str, np.ndarray],
    proj_embs: Optional[Dict[str, np.ndarray]] = None,
    *,
    domain_pack: Optional[DomainPack] = None,
    modality_registry: Optional[ModalityHandlerRegistry] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Extract real, directly comparable physical + latent descriptors via DomainPack & ModalityHandlers.
    """
    pack = domain_pack or get_default_domain_registry().get("cmht")
    mreg = modality_registry or get_default_modality_registry()
    proj_embs = proj_embs or {}
    out: Dict[str, Dict[str, Any]] = {}

    for spec in pack.modality_specs:
        s = spec.sensor_id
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

        quad, rng3, act, motion, summary = mreg.get(spec.handler_type).extract_descriptor(tensors, spec)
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
    predicted_latent: Optional[np.ndarray] = None,
    observed_latent: Optional[np.ndarray] = None,
    *,
    domain_pack: Optional[DomainPack] = None,
) -> Dict[str, Any]:
    """Compare previously reconstructed representation (+ optional latent vector) against newly restored stream."""
    pack = domain_pack or get_default_domain_registry().get("cmht")
    sid = observed_desc["sensor_id"]
    label = pack.sensor_display_names.get(sid, sid)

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

    latent_cos: Optional[float] = None
    if predicted_latent is not None and observed_latent is not None:
        pl = np.nan_to_num(np.asarray(predicted_latent, dtype=np.float32).reshape(-1), nan=0.0)
        ol = np.nan_to_num(np.asarray(observed_latent, dtype=np.float32).reshape(-1), nan=0.0)
        if pl.shape == ol.shape and pl.size > 0:
            pln = float(np.linalg.norm(pl))
            oln = float(np.linalg.norm(ol))
            if pln > 1e-6 and oln > 1e-6:
                latent_cos = round(float(np.clip(np.dot(pl, ol) / (pln * oln), -1.0, 1.0)), 4)

    if latent_cos is not None:
        agreement = round(
            float(np.clip(0.40 * cos_sim + 0.30 * max(0.0, 1.0 - mae * 2.0) + 0.30 * max(0.0, latent_cos), 0.0, 1.0)),
            4,
        )
    else:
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
        "sensor_id": sid,
        "sensor_label": label,
        "information_state": "REVALIDATED",
        "validated": validated,
        "pattern_agreement": agreement,
        "cosine_similarity": round(cos_sim, 4),
        "latent_cosine_similarity": latent_cos,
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
            f"{label} restored and revalidated: "
            f"{round(agreement * 100)}% agreement (MAE {mae:.3f}"
            + (f", latent cos {latent_cos:.3f}" if latent_cos is not None else "")
            + f") vs. temporary reconstruction; recalibration gain set to {recalibration_gain:.2f}x."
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
    neural_recon_descs: Optional[Dict[str, np.ndarray]] = None,
    neural_recon_latents: Optional[Dict[str, np.ndarray]] = None,
    *,
    domain_pack: Optional[DomainPack] = None,
) -> Dict[str, Any]:
    """
    Dynamically reconstruct temporary representations for missing or degraded modalities
    across any DomainPack by fusing surviving physical/neural evidence with decayed history.
    """
    pack = domain_pack or get_default_domain_registry().get("cmht")
    sensor_order = pack.sensor_order
    display_names = pack.sensor_display_names
    coupling_priors = pack.cross_modal_coupling
    lost_map = pack.lost_information_map
    limitations_map = pack.limitations_map

    history_snapshots = list(history_snapshots or [])
    calibration_residuals = calibration_residuals or {}
    fused_presence = round(_safe_mean_prob(cal_probs), 4)

    healthy_sources: List[str] = []
    degraded_sources: List[str] = []
    unavailable_sources: List[str] = []
    for s in sensor_order:
        h = health_info.get(s, {})
        st = str(h.get("state", "UNKNOWN")).upper()
        if not h.get("available", False) or st in ("MISSING", "MALFORMED", "STALE", "UNSYNCED", "UNKNOWN"):
            unavailable_sources.append(s)
        elif st in ("DEGRADED", "RECOVERING"):
            degraded_sources.append(s)
        else:
            healthy_sources.append(s)

    target_sensors = [s for s in sensor_order if s in unavailable_sources or s in degraded_sources]
    reconstructed_modalities: Dict[str, Dict[str, Any]] = {}

    for target in target_sensors:
        h_target = health_info.get(target, {})
        target_state = str(h_target.get("state", "MISSING")).upper()
        t_label = display_names.get(target, target)
        couplings = coupling_priors.get(target, {})

        surv_weights: Dict[str, float] = {}
        for idx, src in enumerate(sensor_order):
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
                "sensor_label": t_label,
                "failure_state": target_state,
                "information_state": "UNCERTAIN",
                "reconstructable": False,
                "what_was_lost": lost_map.get(target, "Direct sensor telemetry"),
                "why_inferred": (
                    f"{t_label} [{target_state}, 0% conf]: reconstruction halted — 0 surviving "
                    f"streams available to constrain estimation."
                ),
                "contributor_weights": {},
                "historical_context": {"used": False, "frames_ago": None, "sample_id": None, "weight": 0.0, "prior_weight": 0.0},
                "reconstructed_representation": None,
                "reconstruction_confidence": 0.0,
                "uncertainty": 1.0,
                "timestamp": round(float(timestamp), 3),
                "limitations": limitations_map.get(target, "Direct measurement unavailable."),
            }
            continue

        quad_acc = np.zeros(4, dtype=np.float32)
        rng_acc = np.zeros(3, dtype=np.float32)
        act_acc = 0.0
        mot_acc = 0.0
        pres_acc = 0.0
        prior_pcts: Dict[str, float] = {}
        cross_modal_preds: List[float] = []

        for src, w in sorted(surv_weights.items(), key=lambda kv: -kv[1]):
            nw = w / denom
            prior_pcts[src] = nw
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

        prior_hist = 0.0
        if hist_entry is not None and hist_weight_raw > 0.0:
            prior_hist = hist_weight_raw / denom
            hd = hist_entry["descriptor"]
            quad_acc += prior_hist * np.asarray(hd.get("spatial_map_2x2") or [0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            rng_acc += prior_hist * np.asarray(hd.get("range_profile_3") or [0.33, 0.33, 0.34], dtype=np.float32)
            act_acc += prior_hist * float(hd.get("activity_scalar", 0.0))
            mot_acc += prior_hist * float(hd.get("motion_scalar", 0.0))
            pres_acc += prior_hist * float(hd.get("presence_prior", fused_presence))

        neural_used = False
        pred_lat_norm = 0.0
        raw_neural_desc = (neural_recon_descs or {}).get(target)
        raw_neural_lat = (neural_recon_latents or {}).get(target)
        if raw_neural_lat is not None and np.isfinite(raw_neural_lat).all():
            pred_lat_norm = round(float(np.linalg.norm(raw_neural_lat)), 4)

        w_neural = 0.65
        w_prior = 0.35
        if raw_neural_desc is not None:
            nd = np.asarray(raw_neural_desc, dtype=np.float32).reshape(-1)
            if nd.size >= 9 and np.isfinite(nd[:9]).all():
                nd = np.clip(nd[:9], 0.0, 1.0)
                quad_acc = w_neural * nd[:4] + w_prior * quad_acc
                rng_acc = w_neural * nd[4:7] + w_prior * rng_acc
                act_acc = w_neural * float(nd[7]) + w_prior * act_acc
                mot_acc = w_neural * float(nd[8]) + w_prior * mot_acc
                neural_used = True

        # Sync contributor attribution with the exact effective blend (65% V3 neural fusion gates α + 35% physical prior/history)
        if neural_used and prior_pcts:
            alpha_raw = {src: max(0.0, float(alphas[sensor_order.index(src)])) for src in prior_pcts}
            alpha_sum = float(sum(alpha_raw.values()))
            if alpha_sum > 1e-6:
                alpha_norm = {src: alpha_raw[src] / alpha_sum for src in prior_pcts}
            else:
                p_surv_sum = max(float(sum(prior_pcts.values())), 1e-6)
                alpha_norm = {src: prior_pcts[src] / p_surv_sum for src in prior_pcts}
            eff_raw = {
                src: w_neural * alpha_norm[src] + w_prior * prior_pcts[src]
                for src in prior_pcts
            }
            eff_hist = w_prior * prior_hist
        else:
            alpha_norm = {}
            eff_raw = dict(prior_pcts)
            eff_hist = prior_hist

        contributor_pcts: Dict[str, float] = {
            src: round(float(val), 4)
            for src, val in sorted(eff_raw.items(), key=lambda kv: -kv[1])
        }
        hist_pct = round(float(eff_hist), 4)
        pct_ints, hist_int = _rounded_pct_ints(contributor_pcts, hist_pct)

        cal_gain = float(calibration_residuals.get(target, {}).get("recalibration_gain", 1.0))
        act_adj = round(float(np.clip(act_acc * cal_gain, 0.0, 1.0)), 4)

        max_possible = sum(coupling_priors.get(target, {}).values()) * 0.45
        coverage_score = min(1.0, surv_total / max(max_possible, 0.35))
        disagreement = float(np.std(cross_modal_preds)) if len(cross_modal_preds) > 1 else 0.15
        cal_penalty = min(0.25, float(calibration_residuals.get(target, {}).get("ema_error", 0.0)) * 0.5)
        raw_conf = 0.65 * coverage_score + 0.25 * max(0.0, 1.0 - disagreement * 2.5) + 0.10 * hist_decay - cal_penalty
        if neural_used:
            raw_conf = min(0.95, raw_conf + 0.08)
        if target in degraded_sources:
            raw_conf = min(0.95, raw_conf + 0.12 * float(h_target.get("quality", 0.0)))
        conf = round(float(np.clip(raw_conf, 0.05, 0.94)), 4)
        rec_unc = round(1.0 - conf, 4)

        strong_predictors = sum(1 for src in surv_weights if couplings.get(src, 0.0) >= 0.55)
        info_state = "INFERRED" if (conf >= 0.42 and (strong_predictors >= 1 or surv_total >= 0.30)) else "UNCERTAIN"

        rec_quad = _norm_quad(quad_acc.tolist())
        rec_rng3 = _norm_simplex3(rng_acc.tolist())
        rep_kind = "neural_masked_latent_ae+temporal" if neural_used else "spatial_grid_and_range_proxy"
        rec_mode = "learned_cross_modal_mae" if neural_used else "cross_modal_prior"

        peak_idx = int(np.argmax(rec_quad)) if len(rec_quad) == 4 else 0
        peak_lbl = _QUAD_LABELS[peak_idx]
        peak_val_pct = round(float(rec_quad[peak_idx]) * 100)
        pres_out = round(float(np.clip(pres_acc, 0.0, 1.0)), 4)
        contrib_str = ", ".join(f"{display_names.get(k, k)} ({pct_ints[k]}%)" for k in contributor_pcts)
        hist_str = f"frame memory t-{hist_age_steps} ({hist_int}%)" if hist_entry is not None and hist_int > 0 else ""
        if contrib_str and hist_str:
            sources_phrase = f"{contrib_str} + {hist_str}"
        else:
            sources_phrase = contrib_str or hist_str or "surviving streams"
        blend_tag = "65% V3 MAE + 35% prior" if neural_used else "cross-modal prior"
        lat_str = f", ||z||={pred_lat_norm:.2f}" if neural_used and pred_lat_norm > 0.0 else ""

        reconstructed_modalities[target] = {
            "sensor_id": target,
            "sensor_label": t_label,
            "failure_state": target_state,
            "information_state": info_state,
            "reconstructable": info_state == "INFERRED",
            "reconstruction_mode": rec_mode,
            "what_was_lost": lost_map.get(target, "Direct sensor measurements"),
            "why_inferred": (
                f"{t_label} [{target_state} → {info_state}, {round(conf * 100)}% conf, {blend_tag}]: "
                f"fused {sources_phrase} → act={act_adj:.2f}, peak {peak_lbl} ({peak_val_pct}%), prior={round(pres_out * 100)}%{lat_str}."
            ),
            "contributor_weights": contributor_pcts,
            "contributor_percentages": pct_ints,
            "historical_context": {
                "used": bool(hist_entry is not None and hist_pct > 0.0),
                "frames_ago": hist_age_steps if hist_entry is not None else None,
                "sample_id": hist_entry.get("sample_id") if hist_entry else None,
                "decay_factor": hist_decay,
                "weight": hist_pct,
                "display_pct": hist_int,
                "prior_weight": round(float(prior_hist), 4),
            },
            "reconstructed_representation": {
                "kind": rep_kind,
                "quad_labels": list(_QUAD_LABELS),
                "spatial_map_2x2": rec_quad,
                "range_labels": list(_RANGE_LABELS),
                "range_profile_3": rec_rng3,
                "activity_scalar": act_adj,
                "motion_scalar": round(float(np.clip(mot_acc, 0.0, 1.0)), 4),
                "presence_prior": pres_out,
                "recalibration_gain_applied": round(cal_gain, 4),
                "reconstruction_mode": rec_mode,
                "predicted_latent_norm": pred_lat_norm,
            },
            "reconstruction_confidence": conf,
            "uncertainty": rec_unc,
            "timestamp": round(float(timestamp), 3),
            "limitations": limitations_map.get(target, "Estimated proxy — verify physically upon sensor return."),
        }

    return {
        "has_reconstruction": len(reconstructed_modalities) > 0,
        "reconstructed_count": sum(1 for v in reconstructed_modalities.values() if v.get("reconstructable")),
        "uncertain_count": sum(1 for v in reconstructed_modalities.values() if not v.get("reconstructable")),
        "history_frames_available": len(history_snapshots),
        "reconstructed_modalities": reconstructed_modalities,
    }
