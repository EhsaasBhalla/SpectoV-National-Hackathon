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


def test_real_data_fallbacks_and_checkpoint_prefix_resilience(tmp_path: Path, dev_bundle_dirs):
    """Ensure HWC uint8 images, different spatial sizes, 3-col points, missing sensors, UTM GPS, and module. weights load cleanly."""
    import shutil
    import numpy as np
    import torch

    dev_dir = dev_bundle_dirs["export_dir"]
    norm = json.loads((dev_dir / "normalization.json").read_text(encoding="utf-8"))
    health_cfg = json.loads((dev_dir / "health_thresholds.json").read_text(encoding="utf-8"))

    # 1) Real-world irregular .npz layout: HxWx3 uint8 RGB (120x160), 2D thermal, 3-col lidar, missing radar/imu, global UTM GPS
    shard_path = tmp_path / "irregular_real_sample.npz"
    rng = np.random.default_rng(123)
    rgb_hwc = rng.integers(30, 220, size=(120, 160, 3), dtype=np.uint8)
    rgb_hwc[30:90, 50:110, :] = np.clip(rgb_hwc[30:90, 50:110, :].astype(np.int32) + 45, 0, 255).astype(np.uint8)
    th_hw = rng.integers(40, 200, size=(120, 160), dtype=np.uint8)
    lidar_xyz = rng.normal(0.0, 6.0, size=(48, 3)).astype(np.float32)
    gps_utm = np.array([543210.0, 4180120.0, 12.5, 0.35], dtype=np.float32)
    np.savez_compressed(shard_path, rgb=rgb_hwc, thermal=th_hw, lidar_pts=lidar_xyz, gps_vec=gps_utm)

    loaded = load_shard_tensors(shard_path)
    assert loaded["rgb"].shape == (3, 120, 160)
    assert loaded["thermal"].shape == (1, 120, 160)
    assert loaded["lidar_pts"].shape == (48, 4)
    assert loaded["radar_pts"].shape == (32, 4) and float(loaded["radar_mask"].sum()) == 0.0
    assert loaded["imu_seq"].shape == (16, 6)

    elig = _sample_elig_row(exact6=True)
    h_info = compute_sensor_health_and_quality(loaded, elig, health_cfg)
    # Global UTM >10 km must NOT trigger false gps_impossible_jump
    assert h_info["gps"]["state"] == "HEALTHY"

    batch = prepare_model_batch(loaded, h_info, norm, torch.device("cpu"), target_image_size=64)
    assert batch["rgb"].shape == (1, 3, 64, 64)
    assert batch["thermal"].shape == (1, 1, 64, 64)

    # 2) Verify DDP "module." state_dict prefix stripping works seamlessly
    ddp_dir = tmp_path / "ddp_export"
    shutil.copytree(dev_dir, ddp_dir)
    sd = torch.load(ddp_dir / "model_state.pt", map_location="cpu", weights_only=True)
    torch.save({f"module.{k}": v for k, v in sd.items()}, ddp_dir / "model_state.pt")
    loaded_model = load_infera_model_from_dir(ddp_dir, torch.device("cpu"))
    with torch.inference_mode():
        out = loaded_model(batch)
        assert tuple(out["logits"].shape) == (1, len(CLASS_NAMES), len(COUNT_BUCKETS))


def test_v2_masked_latent_reconstruction_and_backcompat(tmp_path: Path, dev_bundle_dirs):
    """Verify V2 masked latent/descriptor autoencoder heads, ABSTAIN clamping, and latent revalidation."""
    import shutil
    import numpy as np
    import torch

    from infera_core.models import InferaEnsembleWrapper, InferaMultiModalNet

    dev_dir = dev_bundle_dirs["export_dir"]
    rep_dir = dev_bundle_dirs["replay_dir"]
    idx = json.loads((rep_dir / "replay_index.json").read_text(encoding="utf-8"))
    norm = json.loads((dev_dir / "normalization.json").read_text(encoding="utf-8"))
    health_cfg = json.loads((dev_dir / "health_thresholds.json").read_text(encoding="utf-8"))

    raw_t = load_shard_tensors(rep_dir / idx["samples"][0]["file"])
    elig = _sample_elig_row(exact6=True)
    h_ok = compute_sensor_health_and_quality(raw_t, elig, health_cfg)
    batch = prepare_model_batch(raw_t, h_ok, norm, torch.device("cpu"), target_image_size=64)

    # Single V2 model + ensemble reload check
    v2_m1 = InferaMultiModalNet(emb_dim=64, fusion_mode="gated", use_pretrained_rgb=False, rgb_backbone="compact_cnn", thermal_backbone="compact_cnn", enable_latent_reconstruction=True)
    v2_m2 = InferaMultiModalNet(emb_dim=64, fusion_mode="attention", use_pretrained_rgb=False, rgb_backbone="mini_resnet", thermal_backbone="mini_resnet_1ch", enable_latent_reconstruction=True)
    ens = InferaEnsembleWrapper([v2_m1, v2_m2], [0.6, 0.4], ["m1", "m2"])
    ens.eval()

    with torch.inference_mode():
        out = ens(batch)
        assert "recon_latents" in out and "recon_descs" in out
        assert tuple(out["recon_latents"]["rgb"].shape) == (1, 64)
        assert tuple(out["recon_descs"]["rgb"].shape) == (1, 9)
        assert float(out["recon_descs"]["rgb"].min()) >= 0.0 and float(out["recon_descs"]["rgb"].max()) <= 1.0

        # Zero evidence must clamp logits and reconstruction decoders to exact zeros
        zbatch = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
        for zk in ("avail_mask", "sync_elig", "quality"):
            zbatch[zk].zero_()
        zout = ens(zbatch)
        assert not bool(zout["has_evidence"].any())
        assert torch.allclose(zout["logits"], torch.zeros_like(zout["logits"]))
        assert torch.allclose(zout["recon_descs"]["rgb"], torch.zeros_like(zout["recon_descs"]["rgb"]))

    # Save and reload via load_infera_model_from_dir with enable_latent_reconstruction=True
    v2_dir = tmp_path / "v2_export"
    shutil.copytree(dev_dir, v2_dir)
    torch.save({"m1": v2_m1.state_dict(), "m2": v2_m2.state_dict()}, v2_dir / "model_state.pt")
    cfg = {
        "architecture": "InferaEnsembleWrapper",
        "enable_latent_reconstruction": True,
        "members": [
            {"name": "m1", "weight": 0.6, "embedding_dim": 64, "fusion_mode": "gated", "rgb_backbone": "compact_cnn", "thermal_backbone": "compact_cnn", "enable_latent_reconstruction": True},
            {"name": "m2", "weight": 0.4, "embedding_dim": 64, "fusion_mode": "attention", "rgb_backbone": "mini_resnet", "thermal_backbone": "mini_resnet_1ch", "enable_latent_reconstruction": True},
        ],
        "image_size": 64, "lidar_points": 64, "radar_points": 32, "num_classes": len(CLASS_NAMES), "num_buckets": len(COUNT_BUCKETS),
    }
    (v2_dir / "model_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    reloaded = load_infera_model_from_dir(v2_dir, torch.device("cpu"))
    with torch.inference_mode():
        rout = reloaded(batch)
        assert "recon_descs" in rout

    # Verify neural reconstruction blending + latent cosine similarity in REVALIDATED
    uniform_branch = {s: np.full((len(CLASS_NAMES), 3), 1.0 / 3.0, np.float32) for s in SENSOR_ORDER}
    desc_ok = extract_sensor_descriptors(raw_t, h_ok, uniform_branch)
    h_no_rgb = compute_sensor_health_and_quality(raw_t, elig, health_cfg, forced_unavailable={"rgb": True})
    desc_no_rgb = extract_sensor_descriptors(raw_t, h_no_rgb, uniform_branch)
    neural_descs = {s: rout["recon_descs"][s][0].numpy() for s in SENSOR_ORDER}
    neural_lats = {s: rout["recon_latents"][s][0].numpy() for s in SENSOR_ORDER}
    rec_v2 = reconstruct_missing_modalities(
        descriptors=desc_no_rgb,
        health_info=h_no_rgb,
        alphas=np.array([0.0, 0.4, 0.35, 0.15, 0.05, 0.05], np.float32),
        cal_probs=uniform_branch["thermal"],
        has_evidence=True,
        neural_recon_descs=neural_descs,
        neural_recon_latents=neural_lats,
    )
    rgb_rec = rec_v2["reconstructed_modalities"]["rgb"]
    assert rgb_rec["reconstruction_mode"] == "learned_cross_modal_mae"
    assert rgb_rec["reconstructed_representation"]["kind"] == "neural_masked_latent_ae+temporal"
    assert rgb_rec["reconstructed_representation"]["predicted_latent_norm"] is not None

    reval = compare_reconstructed_to_observed(
        rgb_rec,
        desc_ok["rgb"],
        predicted_latent=neural_lats["rgb"],
        observed_latent=rout["proj_embs"]["rgb"][0].numpy(),
    )
    assert reval["latent_cosine_similarity"] is not None
    assert 0.0 <= reval["pattern_agreement"] <= 1.0


