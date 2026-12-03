"""End-to-end integration verifier covering Auth, Replay, Inference, Recovery, Evaluation, Model Registry, and optional live W&B."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app import create_app
from app.config import (
    AppSettings,
    AuthSettings,
    DatabaseSettings,
    ProfileBudget,
    ReplaySettings,
    WandbSettings,
    load_settings,
)
from app.providers.local_provider import LocalArtifactProvider
from app.providers.wandb_provider import WandbArtifactProvider
from infera_core.constants import SENSOR_ORDER
from infera_core.enums import DeployProfile
from scripts.make_dev_bundle import build_dev_bundle


def verify_full_stack(use_live_wandb: bool = False) -> None:
    with tempfile.TemporaryDirectory(prefix="infera_e2e_") as tmp_dir:
        tmp = Path(tmp_dir)
        bundle_dirs = build_dev_bundle(tmp / "bundle", version_tag="v1")
        catalog_root = tmp / "catalog"
        shutil.copytree(bundle_dirs["export_dir"], catalog_root / "versions" / "v1")
        shutil.copytree(bundle_dirs["export_dir"], catalog_root / "versions" / "v2")
        (catalog_root / "aliases.json").write_text(
            json.dumps({"candidate": "v1", "production": "v2"}),
            encoding="utf-8",
        )

        base_env = load_settings(BACKEND_ROOT, load_env_file=True) if use_live_wandb else None

        for profile in (DeployProfile.STANDARD, DeployProfile.RENDER_FREE):
            wandb_cfg = (
                base_env.wandb
                if (use_live_wandb and base_env is not None)
                else WandbSettings(
                    enabled=False,
                    entity=None,
                    project="infera",
                    artifact_name="infera-model",
                    model_ref="candidate",
                    auto_fetch_on_start=False,
                    allow_latest=False,
                    fallback_enabled=True,
                    local_cache_dir=tmp / f"cache_{profile.value}",
                    local_artifact_dir=catalog_root,
                    allowed_refs=("production", "best-validation", "candidate", "staging"),
                    api_key="synthetic-test-key-must-never-leak",
                )
            )
            cfg = AppSettings(
                wandb=wandb_cfg,
                auth=AuthSettings(
                    mode="token",
                    admin_token="e2e-admin-secret-token-1234",
                    rate_limit_per_min=30,
                ),
                replay=ReplaySettings(
                    replay_bundle_dir=bundle_dirs["replay_dir"],
                    cors_allowed_origins=("http://127.0.0.1:5173",),
                ),
                database=DatabaseSettings(
                    url=f"sqlite:///{(tmp / f'state_{profile.value}.db').as_posix()}",
                    fallback_to_sqlite=True,
                    fallback_sqlite_path=tmp / f"fb_{profile.value}.db",
                ),
                budget=ProfileBudget.for_profile(profile),
            )
            provider = (
                WandbArtifactProvider(
                    entity=wandb_cfg.entity,
                    project=wandb_cfg.project,
                    artifact_name=wandb_cfg.artifact_name,
                    cache_root=wandb_cfg.local_cache_dir,
                    allowed_refs=wandb_cfg.allowed_refs,
                    allow_latest=wandb_cfg.allow_latest,
                    api_key=wandb_cfg.api_key,
                )
                if use_live_wandb
                else LocalArtifactProvider(catalog_root, allow_latest=False)
            )
            app = create_app(
                settings=cfg,
                primary_provider=provider,
                fallback_provider=LocalArtifactProvider(catalog_root, allow_latest=False),
            )
            client = app.test_client()
            try:
                health = client.get("/api/v1/health").get_json()
                assert health["api_ready"] is True and health["model_ready"] is True
                assert "synthetic-test-key-must-never-leak" not in json.dumps(health)

                # Auth lifecycle
                reg = client.post(
                    "/api/v1/auth/register",
                    json={
                        "full_name": "E2E Verifier",
                        "email": "e2e@infera.ai",
                        "password": "StrongPass9",
                        "confirm_password": "StrongPass9",
                    },
                )
                assert reg.status_code == 201
                tok = reg.get_json()["token"]
                assert client.get("/api/v1/auth/me", headers={"X-Session-Token": tok}).status_code == 200
                assert client.post("/api/v1/auth/logout", headers={"X-Session-Token": tok}).status_code == 200
                assert client.get("/api/v1/auth/me", headers={"X-Session-Token": tok}).status_code == 401

                # Previews + Inference + Provenance + Abstain + Recovery + Evaluation
                samples = client.get("/api/v1/samples?limit=1").get_json()["samples"]
                sid = samples[0]["sample_id"]
                assert client.get(f"/api/v1/samples/{sid}/preview/rgb").status_code == 200
                assert client.get(f"/api/v1/samples/{sid}/preview/lidar").status_code == 200
                assert client.get(f"/api/v1/samples/{sid}/preview/imu").status_code == 200

                cmp_inf = client.post(
                    f"/api/v1/inference/{sid}",
                    json={
                        "requested_availability_mask": {s: (s != "rgb") for s in SENSOR_ORDER},
                        "corruption_preset": {"lidar": {"type": "jitter", "severity": 2}},
                        "compare_baseline": True,
                    },
                )
                assert cmp_inf.status_code == 200 and cmp_inf.get_json()["baseline"] is not None
                run_id = cmp_inf.get_json()["run_id"]
                assert client.get(f"/api/v1/provenance/{run_id}").status_code == 200

                abst = client.post(
                    f"/api/v1/inference/{sid}",
                    json={"failure_mask": {s: True for s in SENSOR_ORDER}, "compare_baseline": False},
                )
                assert abst.status_code == 200 and abst.get_json()["decision"] == "ABSTAIN"

                rec = client.post(
                    "/api/v1/recovery/simulate",
                    json={"faulty_sensor": "rgb", "fault_mode": "MISSING", "outage_start": 1, "outage_end": 3},
                )
                assert rec.status_code == 200 and rec.get_json()["n_steps"] <= cfg.budget.max_recovery_steps
                assert client.get("/api/v1/evaluation").status_code == 200

                # Protected Admin auth + hot-swap + rollback
                assert client.post("/api/v1/admin/models/activate", json={"reference": "production"}).status_code == 401
                if not use_live_wandb:
                    hdr = {"X-Admin-Token": "e2e-admin-secret-token-1234"}
                    assert client.post("/api/v1/admin/models/activate", json={"reference": "production"}, headers=hdr).status_code == 200
                    assert client.post("/api/v1/admin/models/rollback", headers=hdr).status_code == 200

                print(
                    f"[E2E PASS] profile={profile.value} source={health['model_source']} "
                    f"model={health['active_model']['model_ref']} abstain=VERIFIED"
                )
            finally:
                app.extensions["infera"].db_manager.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify INFERA end-to-end stack.")
    parser.add_argument("--wandb", action="store_true", help="Attempt live W&B connection using backend/.env.")
    args = parser.parse_args()
    verify_full_stack(use_live_wandb=args.wandb)
