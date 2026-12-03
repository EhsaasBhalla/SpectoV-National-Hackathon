"""Local startup verification exercising W&B-disabled boot and W&B-offline fallback without crashes."""

from __future__ import annotations

import os
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import WandbSettings, load_settings
from app.providers.local_provider import LocalArtifactProvider
from app.providers.wandb_provider import WandbArtifactProvider
from app.services.model_manager import ModelManager
from scripts.make_dev_bundle import build_dev_bundle


def main() -> None:
    artifacts_root = BACKEND_ROOT / "local_artifacts"
    if not (artifacts_root / "model_export" / "artifact_manifest.json").exists():
        build_dev_bundle(artifacts_root)

    os.environ["WANDB_ENABLED"] = "false"
    settings = load_settings(BACKEND_ROOT, load_env_file=False)
    local_provider = LocalArtifactProvider(
        settings.wandb.local_artifact_dir,
        expected_artifact_name=settings.wandb.artifact_name,
        allowed_refs=settings.wandb.allowed_refs,
        allow_latest=settings.wandb.allow_latest,
        default_ref=settings.wandb.model_ref,
    )
    mgr_local = ModelManager(settings=settings, primary_provider=local_provider, fallback_provider=local_provider)
    bundle = mgr_local.initialize()
    assert bundle is not None and mgr_local.is_ready(), "Local boot failed!"
    print(f"[BOOT] Local mode READY: {bundle.model_ref} ({mgr_local.get_model_source()})")

    # Verify W&B unreachable/offline fallback never crashes
    os.environ["WANDB_ENABLED"] = "true"
    os.environ["WANDB_AUTO_FETCH_ON_START"] = "true"
    wb_settings = load_settings(BACKEND_ROOT, load_env_file=False)

    def _offline_api():
        raise ConnectionError("W&B network unreachable test")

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
