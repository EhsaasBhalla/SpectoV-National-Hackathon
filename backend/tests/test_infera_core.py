"""Unit tests for infera_core models, sensor health, preprocessing, and provenance."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from infera_core.constants import CLASS_NAMES, COUNT_BUCKETS, SENSOR_ORDER
from infera_core.health import (
    SensorRecoveryStateMachine,
    apply_sensor_corruption,
    compute_sensor_health_and_quality,
)
from infera_core.models import (
    InferaEnsembleWrapper,
    InferaMultiModalNet,
    apply_temperature,
    compute_scene_uncertainty,
    load_infera_model_from_dir,
)
from infera_core.preprocessing import load_shard_tensors, prepare_model_batch
from infera_core.provenance import build_inference_provenance
from infera_core.reconstructor import (
    compare_reconstructed_to_observed,
    extract_sensor_descriptors,
    reconstruct_missing_modalities,
)


def _sample_elig_row(exact6: bool = True) -> dict:
    row = {}
    for s in SENSOR_ORDER:
        if s in ("rgb", "thermal", "lidar") or exact6:
            row[f"{s}_sync_grade"] = "EXACT"
            row[f"{s}_delta_ms"] = 4.0
            row[f"{s}_eligible"] = True
        else:
            row[f"{s}_sync_grade"] = "MISSING"
            row[f"{s}_delta_ms"] = None
            row[f"{s}_eligible"] = False
    return row


def test_model_reload_and_zero_evidence_abstain(dev_bundle_dirs, ensemble_bundle_dirs):
    dev_dir = dev_bundle_dirs["export_dir"]
    rep_dir = dev_bundle_dirs["replay_dir"]
    idx = json.loads((rep_dir / "replay_index.json").read_text(encoding="utf-8"))
    entry = idx["samples"][0]
    norm = json.loads((dev_dir / "normalization.json").read_text(encoding="utf-8"))
    health_cfg = json.loads((dev_dir / "health_thresholds.json").read_text(encoding="utf-8"))
    cal = json.loads((dev_dir / "calibration.json").read_text(encoding="utf-8"))

    raw_t = load_shard_tensors(rep_dir / entry["file"])
    elig = _sample_elig_row(exact6=True)
    h_info = compute_sensor_health_and_quality(raw_t, elig, health_cfg)
    batch = prepare_model_batch(raw_t, h_info, norm, torch.device("cpu"))

    for bundle_dir, expected_cls in [(dev_dir, InferaMultiModalNet), (ensemble_bundle_dirs["export_dir"], InferaEnsembleWrapper)]:
        model = load_infera_model_from_dir(bundle_dir, torch.device("cpu"))
        assert isinstance(model, expected_cls)

        with torch.inference_mode():
            out = model(batch)
            assert tuple(out["logits"].shape) == (1, len(CLASS_NAMES), len(COUNT_BUCKETS))
            assert bool(out["has_evidence"].any())
            probs = apply_temperature(out["logits"].numpy(), cal["temperature"])
            assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-4)

            zero_b = {k: v.clone() for k, v in batch.items()}
            for z_k in ("avail_mask", "sync_elig", "quality"):
                zero_b[z_k].zero_()
            z_out = model(zero_b)
            assert not bool(z_out["has_evidence"].any())
            assert torch.allclose(z_out["logits"], torch.zeros_like(z_out["logits"]), atol=1e-5)
            z_probs = apply_temperature(z_out["logits"].numpy(), cal["temperature"])
            assert np.allclose(z_probs, 1.0 / 3.0, atol=1e-5)
            assert math.isclose(float(compute_scene_uncertainty(z_probs)[0]), 1.0, rel_tol=1e-4)


def test_sensor_health_all_fault_modes(dev_bundle_dirs):
    dev_dir = dev_bundle_dirs["export_dir"]
    rep_dir = dev_bundle_dirs["replay_dir"]
    idx = json.loads((rep_dir / "replay_index.json").read_text(encoding="utf-8"))
    health_cfg = json.loads((dev_dir / "health_thresholds.json").read_text(encoding="utf-8"))

    raw_t = load_shard_tensors(rep_dir / idx["samples"][0]["file"])
    elig = _sample_elig_row(exact6=True)

    # Clean baseline
    h_clean = compute_sensor_health_and_quality(raw_t, elig, health_cfg)
    assert all(h_clean[s]["state"] == "HEALTHY" for s in SENSOR_ORDER)

    # Forced missing
    h_miss = compute_sensor_health_and_quality(raw_t, elig, health_cfg, forced_unavailable={"rgb": True})
    assert h_miss["rgb"]["state"] == "MISSING" and not h_miss["rgb"]["available"]

    # Unsynced
    unsync_elig = dict(elig, radar_cmht_sync_grade="APPROXIMATE", radar_cmht_eligible=False)
    h_unsync = compute_sensor_health_and_quality(raw_t, unsync_elig, health_cfg)
    assert h_unsync["radar_cmht"]["state"] == "UNSYNCED" and not h_unsync["radar_cmht"]["available"]

    # Stale timestamp
    stale_elig = dict(elig, lidar_delta_ms=health_cfg["max_age_ms"]["lidar"] + 120.0)
    h_stale = compute_sensor_health_and_quality(raw_t, stale_elig, health_cfg)
    assert h_stale["lidar"]["state"] == "STALE" and not h_stale["lidar"]["available"]

    # Laplacian blur degradation
    blur_t, _ = apply_sensor_corruption(raw_t, {"rgb": {"type": "blur", "severity": 3}}, seed=7)
    h_blur = compute_sensor_health_and_quality(blur_t, elig, health_cfg)
    assert h_blur["rgb"]["state"] == "DEGRADED"

    # Frozen frame detection
    h_frozen = compute_sensor_health_and_quality(raw_t, elig, health_cfg, prev_tensors=raw_t)
    assert h_frozen["rgb"]["state"] == "MALFORMED" and h_frozen["rgb"]["reason"] == "frozen_frame"

    # Frozen IMU axes
    imu_t, _ = apply_sensor_corruption(raw_t, {"imu": {"type": "frozen", "severity": 1}}, seed=8)
    h_imu = compute_sensor_health_and_quality(imu_t, elig, health_cfg)
    assert h_imu["imu"]["state"] == "MALFORMED" and h_imu["imu"]["reason"] == "frozen_imu"

    # GPS impossible jump
    gps_t, _ = apply_sensor_corruption(raw_t, {"gps": {"type": "jump", "severity": 1}}, seed=9)
    h_gps = compute_sensor_health_and_quality(gps_t, elig, health_cfg)
    assert h_gps["gps"]["state"] == "MALFORMED" and h_gps["gps"]["reason"] == "gps_impossible_jump"


def test_recovery_state_machine_and_provenance(dev_bundle_dirs):
    dev_dir = dev_bundle_dirs["export_dir"]
    rep_dir = dev_bundle_dirs["replay_dir"]
    idx = json.loads((rep_dir / "replay_index.json").read_text(encoding="utf-8"))
    health_cfg = json.loads((dev_dir / "health_thresholds.json").read_text(encoding="utf-8"))

    raw_t = load_shard_tensors(rep_dir / idx["samples"][0]["file"])
    elig = _sample_elig_row(exact6=False)
    sm = SensorRecoveryStateMachine(health_cfg)
    k_req = int(health_cfg["recovery_valid_samples_K"])

    seq_states = []
    for step in range(k_req + 4):
        forced = {"rgb": True} if step in (1, 2) else {}
        inst = compute_sensor_health_and_quality(raw_t, elig, health_cfg, forced_unavailable=forced)
        sm_out = sm.step(inst)
        seq_states.append(sm_out["rgb"]["state"])

    assert seq_states[0] == "HEALTHY"
    assert seq_states[1] == "MISSING"
    assert seq_states[3] == "RECOVERING"
    assert seq_states[3 + k_req - 1] == "HEALTHY"

    # Provenance boundary check (INFERRED vs ABSTAINED and OBSERVED vs UNAVAILABLE)
    probs_ok = np.tile(np.array([0.05, 0.20, 0.75], np.float32), (len(CLASS_NAMES), 1))
    alphas = np.array([0.0, 0.45, 0.55, 0.0, 0.0, 0.0], np.float32)
    h_partial = compute_sensor_health_and_quality(raw_t, elig, health_cfg, forced_unavailable={"rgb": True})
    dec, reason, tier, scene_state, sensor_status = build_inference_provenance(
        probs_ok, scene_uncertainty=0.25, has_evidence=True, alphas=alphas, sensor_health=h_partial, abstain_threshold=0.90
    )
    assert dec == "ESTIMATE" and reason is None and tier == "partial_core"
    assert scene_state["Car"]["status"] == "INFERRED"
    assert sensor_status["rgb"]["telemetry_status"] == "UNAVAILABLE"
    assert sensor_status["thermal"]["telemetry_status"] == "OBSERVED"

    dec_ab, reason_ab, tier_ab, scene_ab, _ = build_inference_provenance(
        np.full((len(CLASS_NAMES), 3), 1.0 / 3.0, np.float32),
        scene_uncertainty=1.0,
        has_evidence=False,
        alphas=np.zeros(6, np.float32),
        sensor_health=h_partial,
        abstain_threshold=0.90,
    )
    assert dec_ab == "ABSTAIN" and reason_ab is not None and scene_ab["Car"]["status"] == "ABSTAINED"


def test_cross_modal_reconstruction_and_revalidation(dev_bundle_dirs):
    dev_dir = dev_bundle_dirs["export_dir"]
    rep_dir = dev_bundle_dirs["replay_dir"]
    idx = json.loads((rep_dir / "replay_index.json").read_text(encoding="utf-8"))
    health_cfg = json.loads((dev_dir / "health_thresholds.json").read_text(encoding="utf-8"))

    raw_t = load_shard_tensors(rep_dir / idx["samples"][0]["file"])
    elig = _sample_elig_row(exact6=True)
    h_ok = compute_sensor_health_and_quality(raw_t, elig, health_cfg)
    uniform_branch = {s: np.full((len(CLASS_NAMES), 3), 1.0 / 3.0, np.float32) for s in SENSOR_ORDER}
    desc_ok = extract_sensor_descriptors(raw_t, h_ok, uniform_branch)
    assert desc_ok["rgb"]["observed"] is True and len(desc_ok["rgb"]["spatial_map_2x2"]) == 4

    # Fail RGB cleanly while retaining prior healthy observation in temporal history
    h_no_rgb = compute_sensor_health_and_quality(raw_t, elig, health_cfg, forced_unavailable={"rgb": True})
    desc_no_rgb = extract_sensor_descriptors(raw_t, h_no_rgb, uniform_branch)
    rec = reconstruct_missing_modalities(
        descriptors=desc_no_rgb,
        health_info=h_no_rgb,
        alphas=np.array([0.0, 0.38, 0.35, 0.15, 0.06, 0.06], np.float32),
        cal_probs=uniform_branch["thermal"],
        has_evidence=True,
        history_snapshots=[{"sample_id": "s0", "timestamp": 100.0, "descriptors": desc_ok}],
        timestamp=101.0,
    )
    rgb_rec = rec["reconstructed_modalities"]["rgb"]
    assert rgb_rec["information_state"] == "INFERRED"
    assert rgb_rec["reconstructable"] is True
    assert rgb_rec["historical_context"]["used"] is True
    assert "thermal" in rgb_rec["contributor_weights"]

    # When zero evidence exists and history is absent, explicit UNCERTAIN must be emitted
    h_none = compute_sensor_health_and_quality(raw_t, elig, health_cfg, forced_unavailable={s: True for s in SENSOR_ORDER})
    desc_none = extract_sensor_descriptors(raw_t, h_none, uniform_branch)
    rec_none = reconstruct_missing_modalities(
        descriptors=desc_none,
        health_info=h_none,
        alphas=np.zeros(6, np.float32),
        cal_probs=uniform_branch["rgb"],
        has_evidence=False,
        history_snapshots=[],
    )
    assert rec_none["reconstructed_modalities"]["rgb"]["information_state"] == "UNCERTAIN"
    assert rec_none["reconstructed_modalities"]["rgb"]["reconstructable"] is False

    # Compare previously reconstructed RGB against newly observed restored RGB -> REVALIDATED
    reval = compare_reconstructed_to_observed(rgb_rec, desc_ok["rgb"])
    assert reval["information_state"] == "REVALIDATED"
    assert 0.0 <= reval["pattern_agreement"] <= 1.0
    assert reval["reconstruction_mae"] >= 0.0
    assert 0.5 <= reval["recalibration_gain"] <= 1.5
