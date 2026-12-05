"""Local startup and end-to-end backend smoke verification (DB, W&B fallback, render_free switch, services)."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import DatabaseSettings, load_settings
from app.db.engine import DatabaseEngineManager
from app.db.repository import RunStore
from app.providers.local_provider import LocalArtifactProvider
from app.providers.wandb_provider import WandbArtifactProvider
from app.services.evaluation_service import EvaluationService
from app.services.inference_service import InferenceService
from app.services.model_manager import ModelManager
from app.services.recovery_service import RecoveryService
from app.services.replay_service import ReplayService
from app.services.sensor_health_service import SensorHealthService
from infera_core.enums import DeployProfile
from scripts.make_dev_bundle import build_dev_bundle


def _verify_profile(profile: DeployProfile, artifacts_root: Path) -> None:
    os.environ["WANDB_ENABLED"] = "false"
    os.environ["INFERA_DEPLOY_PROFILE"] = profile.value
    settings = load_settings(BACKEND_ROOT, load_env_file=False)

    db_mgr = DatabaseEngineManager(settings.database, settings.budget)
    db_mode = db_mgr.initialize()
    store = RunStore(db_mgr, retention_limit=settings.budget.run_retention_limit)

    local_provider = LocalArtifactProvider(
        settings.wandb.local_artifact_dir,
        expected_artifact_name=settings.wandb.artifact_name,
        allowed_refs=settings.wandb.allowed_refs,
        allow_latest=settings.wandb.allow_latest,
        default_ref=settings.wandb.model_ref,
    )
    mgr = ModelManager(settings=settings, primary_provider=local_provider, fallback_provider=local_provider, run_store=store)
    bundle = mgr.initialize()
    assert bundle is not None and mgr.is_ready(), f"Local boot failed for {profile.value}!"

    replay = ReplayService(
        settings.replay.replay_bundle_dir,
        shard_lru_max=settings.budget.replay_shard_lru_max,
        preview_lru_max=settings.budget.preview_lru_max,
    )
    health = SensorHealthService(replay, session_lru_max=settings.budget.session_health_lru_max)
    inf_svc = InferenceService(mgr, replay, health, run_store=store)
    rec_svc = RecoveryService(mgr, replay, health, max_recovery_steps=settings.budget.max_recovery_steps, run_store=store)
    eval_svc = EvaluationService(settings.replay.replay_bundle_dir, mgr)

    drives = replay.list_drives()
    first_sid = replay.list_samples(limit=1)["samples"][0]["sample_id"]
    res = inf_svc.run_inference(first_sid, failure_mask={"radar": True}, compare_baseline=True)
    assert res["decision"] in ("ESTIMATE", "ABSTAIN")
    assert inf_svc.get_run(res["run_id"]) is not None

    sim = rec_svc.simulate(faulty_sensor="rgb", fault_mode="MISSING", outage_start=1, outage_end=3)
    assert sim["n_steps"] <= settings.budget.max_recovery_steps
    ev = eval_svc.get_summary_bundle()
    assert "metrics" in ev and drives

    print(
        f"[BOOT] Profile={profile.value} READY | db={db_mode} | model={bundle.model_ref} "
        f"| run={res['run_id']} ({res['decision']}) | rec_steps={sim['n_steps']}"
    )
    db_mgr.dispose()


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="infera_boot_") as tmp_dir:
        artifacts_root = Path(tmp_dir)
        build_dev_bundle(artifacts_root)
        os.environ["LOCAL_ARTIFACT_DIR"] = str(artifacts_root / "model_export")
        os.environ["REPLAY_BUNDLE_DIR"] = str(artifacts_root / "replay_bundle")
        os.environ["DB_FALLBACK_SQLITE_PATH"] = str(artifacts_root / "infera_boot_state.db")
        os.environ["DATABASE_URL"] = f"sqlite:///{(artifacts_root / 'infera_boot_state.db').as_posix()}"

        _verify_profile(DeployProfile.STANDARD, artifacts_root)
        _verify_profile(DeployProfile.RENDER_FREE, artifacts_root)

        # Verify unreachable cloud DB falls back cleanly without leaking credentials or crashing
        os.environ["INFERA_DEPLOY_PROFILE"] = DeployProfile.RENDER_FREE.value
        base_settings = load_settings(BACKEND_ROOT, load_env_file=False)
        unreachable_pg = DatabaseSettings(
            url="postgresql://user:boot_test_dummy_pw@127.0.0.1:59999/infera",
            fallback_to_sqlite=True,
            fallback_sqlite_path=artifacts_root / "infera_boot_fb.db",
            connect_timeout=1,
        )
        pg_mgr = DatabaseEngineManager(unreachable_pg, base_settings.budget)
        fb_db_mode = pg_mgr.initialize()
        assert fb_db_mode == "sqlite_fallback"
        hc = pg_mgr.health_check()
        assert "boot_test_dummy_pw" not in str(hc)
        print(f"[BOOT] Unreachable PostgreSQL fallback READY: mode={fb_db_mode}")
        pg_mgr.dispose()

        # Verify W&B unreachable/offline fallback never crashes
        os.environ["WANDB_ENABLED"] = "true"
        os.environ["WANDB_AUTO_FETCH_ON_START"] = "true"
        wb_settings = load_settings(BACKEND_ROOT, load_env_file=False)

        def _offline_api():
            raise ConnectionError("W&B network unreachable test")

        local_provider = LocalArtifactProvider(
            wb_settings.wandb.local_artifact_dir,
            expected_artifact_name=wb_settings.wandb.artifact_name,
            allowed_refs=wb_settings.wandb.allowed_refs,
            allow_latest=wb_settings.wandb.allow_latest,
            default_ref=wb_settings.wandb.model_ref,
        )
        wb_provider = WandbArtifactProvider(
            entity=wb_settings.wandb.entity,
            project=wb_settings.wandb.project,
            artifact_name=wb_settings.wandb.artifact_name,
            cache_root=wb_settings.wandb.local_cache_dir,
            allowed_refs=wb_settings.wandb.allowed_refs,
            allow_latest=wb_settings.wandb.allow_latest,
            api_key=None,
            api_factory=_offline_api,
        )
        mgr_fb = ModelManager(settings=wb_settings, primary_provider=wb_provider, fallback_provider=local_provider)
        fb_bundle = mgr_fb.initialize()
        assert fb_bundle is not None and mgr_fb.get_model_source() == "local_fallback"
        print(f"[BOOT] W&B offline fallback READY: {fb_bundle.model_ref} | detail={mgr_fb.get_last_error()}")


if __name__ == "__main__":
    main()
