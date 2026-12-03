"""Comprehensive unit and integration tests for DB layer, mixins, enums, and domain services."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import func, select

from app.config import (
    AppSettings,
    AuthSettings,
    DatabaseSettings,
    ProfileBudget,
    ReplaySettings,
    WandbSettings,
    mask_database_url,
    normalize_database_url,
)
from app.db.engine import DatabaseEngineManager
from app.db.models import ProvenanceRecord
from app.db.repository import RunStore
from app.providers.local_provider import LocalArtifactProvider
from app.services.evaluation_service import EvaluationService
from app.services.inference_service import (
    InferenceService,
    InvalidInferenceRequestError,
    ModelNotReadyError,
)
from app.services.model_manager import ModelManager
from app.services.recovery_service import RecoveryService
from app.services.replay_service import ReplayAccessError, ReplayNotFoundError, ReplayService
from app.services.sensor_health_service import SensorHealthService
from infera_core.constants import CLASS_NAMES, SENSOR_ORDER
from infera_core.enums import DeployProfile, SensorName


def _build_services(tmp_path: Path, export_dir: Path, replay_dir: Path, profile: DeployProfile = DeployProfile.STANDARD, ready: bool = True):
    budget = ProfileBudget.for_profile(profile)
    db_cfg = DatabaseSettings(
        url=f"sqlite:///{(tmp_path / 'service_test.db').as_posix()}",
        fallback_to_sqlite=True,
        fallback_sqlite_path=tmp_path / "fallback.db",
    )
    w_cfg = WandbSettings(
        enabled=False,
        entity="test-entity",
        project="infera",
        artifact_name="infera-model",
        model_ref="candidate",
        auto_fetch_on_start=False,
        allow_latest=False,
        fallback_enabled=True,
        local_cache_dir=tmp_path / "cache",
        local_artifact_dir=export_dir,
        allowed_refs=("candidate", "production"),
    )
    a_cfg = AuthSettings(mode="local_dev")
    r_cfg = ReplaySettings(replay_bundle_dir=replay_dir, cors_allowed_origins=("http://localhost:5173",))
    settings = AppSettings(wandb=w_cfg, auth=a_cfg, replay=r_cfg, database=db_cfg, budget=budget)
    settings.validate()

    db_mgr = DatabaseEngineManager(db_cfg, budget)
    db_mgr.initialize()
    store = RunStore(db_mgr, retention_limit=budget.run_retention_limit)

    provider = LocalArtifactProvider(export_dir)
    mgr = ModelManager(settings=settings, primary_provider=provider, run_store=store)
    if ready:
        mgr.initialize()
    else:
        mgr._enter_degraded_standby("Simulated standby for unit test.")

    replay = ReplayService(
        replay_dir,
        shard_lru_max=budget.replay_shard_lru_max,
        preview_lru_max=budget.preview_lru_max,
    )
    health = SensorHealthService(replay, session_lru_max=budget.session_health_lru_max)
    inference = InferenceService(mgr, replay, health, run_store=store)
    recovery = RecoveryService(mgr, replay, health, max_recovery_steps=budget.max_recovery_steps, run_store=store)
    evaluation = EvaluationService(replay_dir, mgr)
    return db_mgr, store, mgr, replay, health, inference, recovery, evaluation


def test_enums_db_mixins_and_unreachable_postgres_fallback(tmp_path: Path):
    assert SensorName.RADAR_CMHT == "radar_cmht"
    assert DeployProfile.RENDER_FREE == "render_free"
    assert normalize_database_url("postgres://user:secret@host/db") == "postgresql://user:secret@host/db"
    assert "dummy_secret_pw" not in mask_database_url("postgresql://user:dummy_secret_pw@db.example.com/neondb")

    budget = ProfileBudget.for_profile(DeployProfile.RENDER_FREE)
    bad_pg_cfg = DatabaseSettings(
        url="postgresql://test_user:dummy_pg_secret_pw@127.0.0.1:59999/infera_test",
        fallback_to_sqlite=True,
        fallback_sqlite_path=tmp_path / "pg_fallback.db",
        connect_timeout=1,
    )
    pub = bad_pg_cfg.to_public_dict()
    assert "dummy_pg_secret_pw" not in json.dumps(pub)

    db_mgr = DatabaseEngineManager(bad_pg_cfg, budget)
    mode = db_mgr.initialize()
    assert mode == "sqlite_fallback"

    hc = db_mgr.health_check()
    assert hc["connected"] is True
    assert hc["status"] == "HEALTHY"
    assert "dummy_pg_secret_pw" not in json.dumps(hc)
    db_mgr.dispose()


def test_run_store_mixins_retention_and_pagination(tmp_path: Path, dev_bundle_dirs):
    db_mgr = DatabaseEngineManager(
        DatabaseSettings(
            url=f"sqlite:///{(tmp_path / 'retention.db').as_posix()}",
            fallback_to_sqlite=True,
            fallback_sqlite_path=tmp_path / "fb.db",
        ),
        ProfileBudget.for_profile(DeployProfile.STANDARD),
    )
    db_mgr.initialize()
    store = RunStore(db_mgr, retention_limit=10)

    # Save 12 synthetic runs -> retention_limit=10 prunes 2 oldest runs + child provenance rows
    base_scene = {
        cname: {
            "count_bucket": "1",
            "presence_prob": 0.75,
            "bucket_probs": {"0": 0.25, "1": 0.55, "2+": 0.20},
            "status": "INFERRED",
            "sources": ["rgb", "lidar"],
            "uncertainty": "LOW",
            "uncertainty_score": 0.22,
        }
        for cname in CLASS_NAMES
    }
    base_sensors = {
        s: {
            "state": "HEALTHY",
            "available": True,
            "synchrony_grade": "EXACT",
            "delta_ms": 4.0,
            "quality": 0.9,
            "gate_weight": round(1.0 / len(SENSOR_ORDER), 4),
            "telemetry_status": "OBSERVED",
        }
        for s in SENSOR_ORDER
    }

    for i in range(12):
        store.save_inference_run(
            {
                "run_id": f"run_ret_{i:02d}",
                "drive_id": "drive_a" if i % 2 == 0 else "drive_b",
                "sample_id": f"sample_{i:02d}",
                "timestamp": 1700000000.0 + i,
                "model_ref": "infera-model:v1",
                "calibration_ref": "cal-v1:T=1.0",
                "decision": "ESTIMATE",
                "support_tier": "exact_six",
                "mode": "accuracy_first",
                "uncertainty_score": 0.22,
                "latency_ms": 4.2,
                "requested_availability_mask": {s: True for s in SENSOR_ORDER},
                "corruption_preset": {},
                "scene_state": base_scene,
                "sensor_status": base_sensors,
            }
        )

    assert len(store.list_runs(limit=50)) == 10
    assert store.get_run("run_ret_00") is None
    assert store.get_run("run_ret_11") is not None
    assert len(store.list_runs(drive_id="drive_a", limit=20)) == 5
    assert len(store.list_runs(limit=3, offset=2)) == 3

    prov = store.get_provenance("run_ret_11")
    assert prov is not None and len(prov["fields"]) == len(CLASS_NAMES)

    with db_mgr.session() as sess:
        prov_count = int(sess.scalar(select(func.count(ProvenanceRecord.id))) or 0)
        assert prov_count == 10 * len(CLASS_NAMES)
    db_mgr.dispose()


def test_replay_service_indexed_lookup_previews_and_security(tmp_path: Path, dev_bundle_dirs):
    _, _, _, replay, _, _, _, _ = _build_services(
        tmp_path, dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"], profile=DeployProfile.RENDER_FREE
    )
    assert replay.is_available()
    drives = replay.list_drives()
    assert len(drives) == 2

    listed = replay.list_samples(drive_id="drive_night_rain_2", split="test", limit=5, offset=2)
    assert listed["total"] == 12
    assert len(listed["samples"]) == 5
    assert "file" not in json.dumps(listed)

    sid = "drive_dusk_clear_0_test_0000"
    detail = replay.get_sample_detail(sid)
    assert detail["previous_sample_id"] is None
    assert detail["next_sample_id"] == "drive_dusk_clear_0_test_0001"

    # Security: reject directory traversal
    with pytest.raises(ReplayAccessError):
        replay.get_sample_entry("../secrets")
    with pytest.raises(ReplayAccessError):
        replay._confine_path("../../outside.npz")
    with pytest.raises(ReplayNotFoundError):
        replay.get_sample_entry("nonexistent_sample_99")

    # PNG rendering + corrupted preview distinctness
    rgb_png = replay.render_camera_png(sid, "rgb")
    th_png = replay.render_camera_png(sid, "thermal")
    blur_png = replay.render_camera_png(sid, "rgb", corruption_spec={"rgb": {"type": "blur", "severity": 3}})
    assert rgb_png.startswith(b"\x89PNG")
    assert th_png.startswith(b"\x89PNG")
    assert blur_png != rgb_png

    # BEV point extraction + alias canonicalization + aux telemetry
    radar_bev = replay.extract_point_cloud_bev(sid, "radar", max_points=16)
    assert radar_bev["modality"] == "radar_cmht"
    assert radar_bev["returned_points"] <= 16
    aux = replay.extract_aux_telemetry(sid)
    assert aux["imu"]["steps"] == 16
    assert len(aux["gps"]["vector"]) == 4


def test_sensor_health_service_prevents_false_freeze_and_catches_real_freeze(tmp_path: Path, dev_bundle_dirs):
    health_cfg = json.loads((dev_bundle_dirs["export_dir"] / "health_thresholds.json").read_text(encoding="utf-8"))
    _, _, _, replay, health_svc, _, _, _ = _build_services(
        tmp_path, dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"]
    )
    sid0 = "drive_dusk_clear_0_test_0000"
    # Re-running the same sample_id must NOT false-alarm frozen_frame
    _, h1, _ = health_svc.assess_sample(sid0, health_cfg, session_key="s1")
    _, h2, _ = health_svc.assess_sample(sid0, health_cfg, session_key="s1")
    assert all(h1[s]["state"] == "HEALTHY" for s in SENSOR_ORDER)
    assert all(h2[s]["state"] == "HEALTHY" for s in SENSOR_ORDER)

    # Create isolated 2-sample replay clip with identical tensors on distinct sample_ids -> freeze MUST trigger
    dup_dir = tmp_path / "dup_replay"
    shutil.copytree(dev_bundle_dirs["replay_dir"], dup_dir)
    idx_path = dup_dir / "replay_index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    idx["samples"][1]["file"] = idx["samples"][0]["file"]  # exact same tensor bytes for sample 1
    idx_path.write_text(json.dumps(idx), encoding="utf-8")

    dup_replay = ReplayService(dup_dir)
    dup_health = SensorHealthService(dup_replay)
    dup_health.assess_sample("drive_dusk_clear_0_test_0000", health_cfg, session_key="s2")
    _, h_frozen, _ = dup_health.assess_sample("drive_dusk_clear_0_test_0001", health_cfg, session_key="s2")
    assert h_frozen["rgb"]["state"] == "MALFORMED"
    assert h_frozen["rgb"]["reason"] == "frozen_frame"


def test_inference_service_baseline_abstain_and_provenance(tmp_path: Path, dev_bundle_dirs):
    db_mgr, store, mgr, _, _, inference, _, _ = _build_services(
        tmp_path, dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"], ready=False
    )
    with pytest.raises(ModelNotReadyError):
        inference.run_inference("drive_dusk_clear_0_test_0000")

    # Bring model online
    mgr.initialize()
    sid = "drive_dusk_clear_0_test_0000"

    with pytest.raises(InvalidInferenceRequestError):
        inference.run_inference(sid, mode="invalid_mode")

    # 1) Full baseline exact_six run
    res_ok = inference.run_inference(sid)
    assert res_ok["decision"] == "ESTIMATE"
    assert res_ok["support_tier"] == "exact_six"
    assert len(res_ok["scene_state"]) == len(CLASS_NAMES)
    assert res_ok["baseline"] is None
    assert inference.get_run(res_ok["run_id"]) is not None

    # 2) Masked + corrupted run with counterfactual baseline + radar alias
    res_fault = inference.run_inference(
        sid,
        failure_mask={"radar": True},
        corruption_preset={"rgb": {"type": "blur", "severity": 3}},
        compare_baseline=True,
    )
    assert res_fault["baseline"] is not None
    assert res_fault["sensor_status"]["radar_cmht"]["state"] == "MISSING"
    assert res_fault["sensor_status"]["rgb"]["state"] == "DEGRADED"

    # 3) Zero-evidence full blackout -> guaranteed ABSTAIN + ABSTAINED provenance
    res_abs = inference.run_inference(
        sid,
        availability_mask={s: False for s in SENSOR_ORDER},
        compare_baseline=False,
    )
    assert res_abs["decision"] == "ABSTAIN"
    assert res_abs["support_tier"] == "none"
    assert all(
        v["status"] == "ABSTAINED" and v["count_bucket"] == "ABSTAINED" and v["presence_prob"] is None
        for v in res_abs["scene_state"].values()
    )

    prov = store.get_provenance(res_abs["run_id"])
    assert prov is not None and prov["decision"] == "ABSTAIN"
    db_mgr.dispose()


def test_recovery_service_transitions_and_render_free_budget(tmp_path: Path, dev_bundle_dirs):
    db_mgr, store, _, _, _, _, recovery, _ = _build_services(
        tmp_path, dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"], profile=DeployProfile.STANDARD
    )
    # 1) MISSING outage [1, 3) on 12-frame clip -> 3 RECOVERING steps, K=4th step reaches HEALTHY
    sim_miss = recovery.simulate(faulty_sensor="rgb", fault_mode="MISSING", outage_start=1, outage_end=3)
    states_miss = [st["faulty_sensor_state"] for st in sim_miss["steps"]]
    assert states_miss[0] == "HEALTHY"
    assert states_miss[1] == "MISSING"
    assert states_miss[2] == "MISSING"
    assert states_miss[3:6] == ["RECOVERING", "RECOVERING", "RECOVERING"]
    assert states_miss[6] == "HEALTHY"
    assert sim_miss["recovered_steps"] == 4
    assert recovery.get_simulation(sim_miss["sim_id"]) is not None

    # 2) DEGRADED outage [1, 5) (>= N=3 windows) -> DEGRADED -> RECOVERING (3 steps) -> HEALTHY
    sim_deg = recovery.simulate(faulty_sensor="rgb", fault_mode="DEGRADED", outage_start=1, outage_end=5)
    states_deg = [st["faulty_sensor_state"] for st in sim_deg["steps"]]
    assert "DEGRADED" in states_deg[1:5]
    assert states_deg[5:8] == ["RECOVERING", "RECOVERING", "RECOVERING"]
    assert states_deg[8] == "HEALTHY"

    # 2b) Short bounded DEGRADED outage [2, 4) (2 frames < N=3) -> must still demonstrate DEGRADED -> RECOVERING -> HEALTHY
    sim_short_deg = recovery.simulate(faulty_sensor="lidar", fault_mode="DEGRADED", outage_start=2, outage_end=4)
    short_states = [st["faulty_sensor_state"] for st in sim_short_deg["steps"]]
    assert short_states[2:4] == ["DEGRADED", "DEGRADED"]
    assert short_states[4:7] == ["RECOVERING", "RECOVERING", "RECOVERING"]
    assert short_states[7] == "HEALTHY"
    assert sim_short_deg["recovered_steps"] == 4
    db_mgr.dispose()

    # 3) render_free step budget strictly capped at max_recovery_steps=10
    rf_tmp = tmp_path / "rf"
    rf_tmp.mkdir(parents=True, exist_ok=True)
    db_rf, _, _, _, _, _, rec_rf, _ = _build_services(
        rf_tmp, dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"], profile=DeployProfile.RENDER_FREE
    )
    sim_rf = rec_rf.simulate(faulty_sensor="rgb", fault_mode="MISSING", max_steps=50)
    assert sim_rf["n_steps"] == 10
    db_rf.dispose()


def test_evaluation_service_metrics_and_graceful_missing_files(tmp_path: Path, dev_bundle_dirs):
    db_mgr, _, _, _, _, _, _, evaluation = _build_services(
        tmp_path, dev_bundle_dirs["export_dir"], dev_bundle_dirs["replay_dir"]
    )
    summary = evaluation.get_summary_bundle()
    assert summary["metrics"]["macro_f1_supported_classes"] == pytest.approx(0.74)
    assert summary["exact6_metrics"]["macro_f1_supported_classes"] == pytest.approx(0.81)
    assert len(summary["slices"]["per_drive_metrics"]) == 2
    assert isinstance(summary["slices"]["per_drive_metrics"][0]["macro_f1"], float)
    assert "LiDAR" in summary["eval_scope_note"]

    # Delete optional CSV/JSON reports -> should degrade gracefully using active bundle metadata without crashing
    eval_dir = dev_bundle_dirs["replay_dir"] / "evaluation"
    shutil.rmtree(eval_dir)
    fallback_summary = evaluation.get_summary_bundle()
    assert fallback_summary["metrics"]["macro_f1_supported_classes"] == pytest.approx(0.74)
    assert fallback_summary["stress_tests"]["validation_stress_tests"]["status"] == "UNAVAILABLE"
    assert fallback_summary["slices"]["per_mask_metrics"] == []
    db_mgr.dispose()
