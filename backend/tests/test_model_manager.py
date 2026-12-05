"""Integration tests for W&B/local providers, contract validation, offline fallback, atomic swap, and rollback."""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path

import pytest

from app.config import AppSettings, AuthSettings, DatabaseSettings, ProfileBudget, ReplaySettings, WandbSettings
from app.db.engine import DatabaseEngineManager
from app.db.repository import RunStore
from app.providers.base import ArtifactRefRejectedError, ArtifactResolutionError
from app.providers.local_provider import LocalArtifactProvider
from app.providers.wandb_provider import WandbArtifactProvider
from app.services.artifact_verifier import ArtifactVerificationError
from app.services.contract_validator import ContractValidationError
from app.services.model_manager import ModelManager, RollbackUnavailableError
from app.services.warmup_service import WarmupError
from infera_core.enums import DeployProfile
from scripts.make_dev_bundle import build_dev_bundle


def _make_settings(
    tmp_path: Path,
    local_dir: Path,
    wandb_enabled: bool = False,
    auto_fetch: bool = False,
    allow_latest: bool = False,
    fallback_enabled: bool = True,
    model_ref: str = "candidate",
    api_key: str | None = None,
    deploy_profile: DeployProfile = DeployProfile.STANDARD,
) -> AppSettings:
    w_cfg = WandbSettings(
        enabled=wandb_enabled,
        entity="test-entity",
        project="infera",
        artifact_name="infera-model",
        model_ref=model_ref,
        auto_fetch_on_start=auto_fetch,
        allow_latest=allow_latest,
        fallback_enabled=fallback_enabled,
        local_cache_dir=tmp_path / "model_cache",
        local_artifact_dir=local_dir,
        allowed_refs=("production", "best-validation", "candidate", "staging"),
        api_key=api_key,
    )
    a_cfg = AuthSettings(mode="token", admin_token="super-secret-admin-token-1234", rate_limit_per_min=30)
    r_cfg = ReplaySettings(replay_bundle_dir=tmp_path / "replay_bundle", cors_allowed_origins=("http://localhost:5173",))
    d_cfg = DatabaseSettings(
        url=f"sqlite:///{(tmp_path / 'infera_state.db').as_posix()}",
        fallback_to_sqlite=True,
        fallback_sqlite_path=tmp_path / "fallback_state.db",
    )
    budget = ProfileBudget.for_profile(deploy_profile)
    s = AppSettings(wandb=w_cfg, auth=a_cfg, replay=r_cfg, database=d_cfg, budget=budget)
    s.validate()
    return s


def test_1_and_2_load_pinned_version_and_approved_alias(tmp_path: Path, versioned_catalog: Path):
    settings = _make_settings(tmp_path, versioned_catalog, model_ref="candidate")
    provider = LocalArtifactProvider(versioned_catalog, allow_latest=settings.wandb.allow_latest)
    mgr = ModelManager(settings=settings, primary_provider=provider)
    bundle = mgr.initialize()
    assert bundle is not None
    assert bundle.resolved.version == "v1"

    b_prod = mgr.activate("infera-model", "production")
    assert b_prod.resolved.version == "v2"
    b_pinned = mgr.activate("infera-model", "v1")
    assert b_pinned.resolved.version == "v1"


def test_3_and_4_reject_unknown_ref_and_disallowed_latest(tmp_path: Path, versioned_catalog: Path):
    settings = _make_settings(tmp_path, versioned_catalog, allow_latest=False)
    provider = LocalArtifactProvider(versioned_catalog, allow_latest=False)
    mgr = ModelManager(settings=settings, primary_provider=provider)
    mgr.initialize()

    with pytest.raises(ArtifactRefRejectedError):
        mgr.activate("infera-model", "unapproved-branch")
    with pytest.raises(ArtifactRefRejectedError):
        mgr.activate("wrong-artifact", "production")
    with pytest.raises(ArtifactRefRejectedError):
        mgr.activate("infera-model", "latest")

    # Config-level latest rejection too
    with pytest.raises(ValueError):
        _make_settings(tmp_path, versioned_catalog, allow_latest=False, model_ref="latest")


def test_5_checksum_mismatch_retains_prior_model(tmp_path: Path, versioned_catalog: Path):
    settings = _make_settings(tmp_path, versioned_catalog, model_ref="candidate")
    provider = LocalArtifactProvider(versioned_catalog)
    mgr = ModelManager(settings=settings, primary_provider=provider)
    b1 = mgr.initialize()
    assert b1 is not None and b1.resolved.version == "v1"

    # Corrupt model_config.json inside v2 without updating checksum manifest
    cfg_v2 = versioned_catalog / "versions" / "v2" / "model_config.json"
    cfg_v2.write_text(cfg_v2.read_text(encoding="utf-8") + "\n ", encoding="utf-8")

    with pytest.raises(ArtifactVerificationError):
        mgr.activate("infera-model", "v2")
    assert mgr.get_active_bundle() is b1


def test_6_schema_contract_mismatch_rejected(tmp_path: Path, versioned_catalog: Path):
    settings = _make_settings(tmp_path, versioned_catalog, model_ref="candidate")
    provider = LocalArtifactProvider(versioned_catalog)
    mgr = ModelManager(settings=settings, primary_provider=provider)
    b1 = mgr.initialize()

    # Corrupt sensor_order inside v2 AND re-sign manifest so ArtifactVerifier passes and ContractValidator rejects
    from app.services.artifact_verifier import compute_sha256_file
    v2_dir = versioned_catalog / "versions" / "v2"
    contract = json.loads((v2_dir / "model_contract.json").read_text(encoding="utf-8"))
    contract["sensor_order"] = ["rgb"]
    (v2_dir / "model_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    manifest = json.loads((v2_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    manifest["files"]["model_contract.json"] = compute_sha256_file(v2_dir / "model_contract.json")
    (v2_dir / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with pytest.raises(ContractValidationError):
        mgr.activate("infera-model", "v2")
    assert mgr.get_active_bundle() is b1


def test_7_smoke_inference_failure_rejected(tmp_path: Path, versioned_catalog: Path):
    from app.services.artifact_verifier import compute_sha256_file
    import torch

    settings = _make_settings(tmp_path, versioned_catalog, model_ref="candidate")
    provider = LocalArtifactProvider(versioned_catalog)
    mgr = ModelManager(settings=settings, primary_provider=provider)
    b1 = mgr.initialize()

    # Inject NaN weight into v2 fusion_head and re-sign manifest so loader passes but warmup rejects NaN logits
    v2_dir = versioned_catalog / "versions" / "v2"
    st = torch.load(v2_dir / "model_state.pt", map_location="cpu", weights_only=True)
    first_member = next(iter(st.keys()))
    st[first_member]["fusion_head.0.bias"].fill_(float("nan"))
    torch.save(st, v2_dir / "model_state.pt")
    manifest = json.loads((v2_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
    manifest["files"]["model_state.pt"] = compute_sha256_file(v2_dir / "model_state.pt")
    (v2_dir / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with pytest.raises(WarmupError):
        mgr.activate("infera-model", "v2")
    assert mgr.get_active_bundle() is b1


def test_8_wandb_offline_fallback_cached_and_non_crashing_standby(tmp_path: Path, dev_bundle_dirs):
    # A) W&B unavailable/offline, fallback to local_artifact_dir succeeds
    local_dir = dev_bundle_dirs["export_dir"]
    settings = _make_settings(
        tmp_path, local_dir, wandb_enabled=True, auto_fetch=True, fallback_enabled=True, api_key=None
    )

    def _failing_api():
        raise ConnectionError("Simulated offline W&B outage")

    wb_provider = WandbArtifactProvider(
        entity="test-entity",
        project="infera",
        artifact_name="infera-model",
        cache_root=settings.wandb.local_cache_dir,
        api_factory=_failing_api,
    )
    fb_provider = LocalArtifactProvider(local_dir)
    mgr = ModelManager(settings=settings, primary_provider=wb_provider, fallback_provider=fb_provider)
    bundle = mgr.initialize()
    assert bundle is not None
    assert mgr.is_ready() and mgr.get_model_source() == "local_fallback"
    assert "unavailable" in (mgr.get_last_error() or "").lower()

    # B) W&B fails AND previously cached artifact exists inside MODEL_LOCAL_CACHE (even with no fallback_provider)
    cached_bundle = build_dev_bundle(tmp_path / "cached_src", version_tag="v9", ensemble=False)
    cache_target = settings.wandb.local_cache_dir / "infera-model" / "v9_deadbeef"
    cache_target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cached_bundle["export_dir"], cache_target)
    mgr_cached = ModelManager(settings=settings, primary_provider=wb_provider, fallback_provider=None)
    b_cached = mgr_cached.initialize()
    assert b_cached is not None and b_cached.resolved.version == "v9_deadbeef"
    assert mgr_cached.get_model_source() == "local_fallback"

    # C) Both W&B AND all local caches/fallbacks fail -> process MUST NOT crash; reports clean degraded_unloaded standby
    empty_dir = tmp_path / "nonexistent_local"
    settings_empty = _make_settings(tmp_path, empty_dir, wandb_enabled=True, auto_fetch=True, fallback_enabled=True)
    wb_empty = WandbArtifactProvider(
        entity="test-entity",
        project="infera",
        artifact_name="infera-model",
        cache_root=tmp_path / "empty_cache",
        api_factory=_failing_api,
    )
    mgr_down = ModelManager(settings=settings_empty, primary_provider=wb_empty, fallback_provider=LocalArtifactProvider(empty_dir))
    res_down = mgr_down.initialize()
    assert res_down is None
    assert not mgr_down.is_ready()
    assert mgr_down.get_model_source() == "degraded_unloaded"
    assert mgr_down.get_last_error() is not None


def test_9_and_10_concurrent_hot_swap_and_rollback(tmp_path: Path, versioned_catalog: Path):
    settings = _make_settings(tmp_path, versioned_catalog, model_ref="candidate")
    provider = LocalArtifactProvider(versioned_catalog)
    mgr = ModelManager(settings=settings, primary_provider=provider)
    b1 = mgr.initialize()
    assert b1 is not None and b1.resolved.version == "v1"

    observed_versions = []
    stop_flag = threading.Event()

    def _reader():
        while not stop_flag.is_set():
            cur = mgr.get_active_bundle()
            if cur is not None:
                observed_versions.append(cur.resolved.version)
            time.sleep(0.001)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    b2 = mgr.activate("infera-model", "production")
    assert b2.resolved.version == "v2"
    stop_flag.set()
    t.join(timeout=2.0)
    assert set(observed_versions).issubset({"v1", "v2"})

    # Rollback to v1
    b_back = mgr.rollback(actor="test_admin")
    assert b_back.resolved.version == "v1"
    with pytest.raises(RollbackUnavailableError):
        mgr.rollback(actor="test_admin")


def test_11_and_12_no_secret_exposure_and_audit_trail(tmp_path: Path, versioned_catalog: Path):
    settings = _make_settings(
        tmp_path,
        versioned_catalog,
        wandb_enabled=True,
        auto_fetch=False,
        api_key="dummy_test_api_credential_must_never_leak",
    )
    pub_dump = json.dumps({
        "wandb": settings.wandb.to_public_dict(),
        "auth": settings.auth.to_public_dict(),
        "replay": settings.replay.to_public_dict(),
    })
    assert "dummy_test_api_credential_must_never_leak" not in pub_dump
    assert "super-secret-admin-token-1234" not in pub_dump

    provider = LocalArtifactProvider(versioned_catalog)
    mgr = ModelManager(settings=settings, primary_provider=provider, fallback_provider=provider)
    mgr.initialize()
    mgr.activate("infera-model", "production", actor="operator_token")
    with pytest.raises(ArtifactRefRejectedError):
        mgr.activate("infera-model", "latest", actor="untrusted_attempt")

    catalog_dump = json.dumps({"models": mgr.list_models(), "audit": mgr.get_audit_log()}, default=str)
    assert "dummy_test_api_credential_must_never_leak" not in catalog_dump
    assert "super-secret-admin-token-1234" not in catalog_dump
    assert any(a["status"] == "rejected" for a in mgr.get_audit_log())


def test_13_render_free_rollback_and_run_store_audit(tmp_path: Path, versioned_catalog: Path):
    import torch
    from app.providers.base import ResolvedArtifact

    settings = _make_settings(
        tmp_path,
        versioned_catalog,
        model_ref="candidate",
        deploy_profile=DeployProfile.RENDER_FREE,
    )
    db_mgr = DatabaseEngineManager(settings.database, settings.budget)
    db_mgr.initialize()
    store = RunStore(db_mgr, retention_limit=settings.budget.run_retention_limit)

    provider = LocalArtifactProvider(versioned_catalog)
    mgr = ModelManager(settings=settings, primary_provider=provider, run_store=store)
    b1 = mgr.initialize()
    assert b1 is not None and b1.resolved.version == "v1"
    assert torch.get_num_threads() == 1

    b2 = mgr.activate("infera-model", "production", actor="render_ops")
    assert b2.resolved.version == "v2"
    assert len(mgr._history) == 1
    assert isinstance(mgr._history[0], ResolvedArtifact)

    listing = mgr.list_models()
    assert listing["deploy_profile"] == "render_free"
    assert listing["rollback_mode"] == "lazy_reload"
    assert listing["active_model"]["runtime_note"] is not None

    b_back = mgr.rollback(actor="render_ops")
    assert b_back.resolved.version == "v1"
    assert b_back is not b1  # Reloaded cleanly instead of pin-retaining heavyweight weights

    persisted_audit = store.list_model_audit(limit=10)
    actions = {ev["action"] for ev in persisted_audit}
    assert {"activate", "rollback"}.issubset(actions)
    assert all(ev["source_kind"] for ev in persisted_audit)


def test_14_wandb_replay_bundle_sync_and_safe_failure(tmp_path: Path, dev_bundle_dirs):
    from app import create_app

    src_replay = dev_bundle_dirs["replay_dir"]
    target_replay = tmp_path / "synced_replay"
    calls = {"count": 0}

    class _FakeReplayArtifact:
        def download(self, root: str) -> str:
            out_dir = Path(root) / "replay_bundle"
            shutil.copytree(src_replay, out_dir)
            return str(Path(root))

    class _FakeApi:
        def artifact(self, qpath: str, type: str = "dataset"):
            calls["count"] += 1
            assert type == "dataset"
            assert qpath.endswith("infera-replay-bundle:latest-replay")
            return _FakeReplayArtifact()

    wb = WandbArtifactProvider(
        entity="test-entity",
        project="infera",
        artifact_name="infera-model",
        cache_root=tmp_path / "wb_cache",
        api_factory=lambda: _FakeApi(),
    )
    synced = wb.sync_replay_bundle(target_replay)
    assert synced == target_replay
    assert (target_replay / "replay_index.json").exists()
    assert calls["count"] == 1

    # Second call skips network download cleanly when replay_index.json already exists
    wb.sync_replay_bundle(target_replay)
    assert calls["count"] == 1

    # Startup with sync_replay_bundle=True and failing W&B API logs cleanly without crashing Flask app
    failing_replay = tmp_path / "missing_replay"
    w_cfg = WandbSettings(
        enabled=True,
        entity="test-entity",
        project="infera",
        artifact_name="infera-model",
        model_ref="candidate",
        auto_fetch_on_start=False,
        allow_latest=False,
        fallback_enabled=True,
        local_cache_dir=tmp_path / "model_cache",
        local_artifact_dir=dev_bundle_dirs["export_dir"],
        allowed_refs=("production", "best-validation", "candidate", "staging", "v2-masked-latent"),
        sync_replay_bundle=True,
    )
    app_cfg = AppSettings(
        wandb=w_cfg,
        auth=AuthSettings(mode="local_dev"),
        replay=ReplaySettings(replay_bundle_dir=failing_replay, cors_allowed_origins=("http://localhost:5173",)),
        database=DatabaseSettings(
            url=f"sqlite:///{(tmp_path / 'sync_fail.db').as_posix()}",
            fallback_to_sqlite=True,
            fallback_sqlite_path=tmp_path / "sync_fail_fb.db",
        ),
        budget=ProfileBudget.for_profile(DeployProfile.STANDARD),
    )

    def _down_api():
        raise ConnectionError("W&B unavailable")

    wb_down = WandbArtifactProvider(
        entity="test-entity",
        project="infera",
        artifact_name="infera-model",
        cache_root=tmp_path / "wb_down_cache",
        api_factory=_down_api,
    )
    app = create_app(
        settings=app_cfg,
        auto_init_model=False,
        primary_provider=wb_down,
        fallback_provider=LocalArtifactProvider(dev_bundle_dirs["export_dir"]),
    )
    assert app is not None
    assert not (failing_replay / "replay_index.json").exists()
