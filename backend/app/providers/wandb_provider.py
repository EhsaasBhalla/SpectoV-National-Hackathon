"""Weights & Biases Artifact registry provider with atomic staging cache."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.providers.base import (
    ArtifactResolutionError,
    ModelArtifactProvider,
    ResolvedArtifact,
    validate_artifact_reference,
)


def _safe_cache_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())


class WandbArtifactProvider(ModelArtifactProvider):
    """Downloads and verifies versioned/aliased INFERA model artifacts from W&B into atomic cache dirs."""

    def __init__(
        self,
        entity: Optional[str],
        project: str,
        artifact_name: str,
        cache_root: Path,
        allowed_refs: Tuple[str, ...] = ("production", "best-validation", "candidate", "staging", "v2-masked-latent", "v3-grandmaster"),
        allow_latest: bool = False,
        api_key: Optional[str] = None,
        api_factory: Optional[Callable[[], Any]] = None,
    ):
        self.entity = entity
        self.project = project
        self.artifact_name = artifact_name
        self.cache_root = Path(cache_root)
        self.allowed_refs = allowed_refs
        self.allow_latest = allow_latest
        self._api_key = api_key
        self._api_factory = api_factory

    def _build_api(self) -> Any:
        if self._api_factory is not None:
            return self._api_factory()
        try:
            import wandb
        except Exception as exc:  # pragma: no cover
            raise ArtifactResolutionError(f"wandb SDK is unavailable: {exc}") from exc
        if self._api_key and not os.environ.get("WANDB_API_KEY"):
            os.environ["WANDB_API_KEY"] = self._api_key
        if not os.environ.get("WANDB_API_KEY"):
            raise ArtifactResolutionError(
                "WANDB_API_KEY is not configured; cannot download remote W&B artifact."
            )
        return wandb.Api()

    def list_cached_artifacts(self, artifact_name: Optional[str] = None) -> List[ResolvedArtifact]:
        """Scan local W&B cache directory for previously downloaded artifact bundles (newest first)."""
        name = artifact_name or self.artifact_name
        art_dir = self.cache_root / name
        if not art_dir.is_dir():
            return []
        candidates = sorted(
            [p for p in art_dir.iterdir() if p.is_dir() and not p.name.startswith(".") and (p / "artifact_manifest.json").exists()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        out: List[ResolvedArtifact] = []
        for cdir in candidates:
            out.append(
                ResolvedArtifact(
                    artifact_name=name,
                    reference=cdir.name,
                    version=cdir.name,
                    digest=cdir.name,
                    aliases=[],
                    source_kind="local_fallback",
                    path=cdir,
                    metadata={"cached_fallback": True},
                )
            )
        return out

    def _qualified_path(self, artifact_name: str, reference: str) -> str:
        prefix = f"{self.entity}/{self.project}" if self.entity else self.project
        return f"{prefix}/{artifact_name}:{reference}"

    def list_allowed_models(self) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        try:
            api = self._build_api()
            prefix = f"{self.entity}/{self.project}" if self.entity else self.project
            collections = api.artifact_type(type_name="model", project=prefix).collections()
            for col in collections:
                if col.name != self.artifact_name:
                    continue
                for art in col.artifacts():
                    ver = str(getattr(art, "version", "unknown"))
                    aliases = [str(a) for a in (getattr(art, "aliases", []) or [])]
                    approved_aliases = [a for a in aliases if a in self.allowed_refs or (self.allow_latest and a == "latest")]
                    if not approved_aliases and not re.match(r"^v\d+$", ver):
                        continue
                    ref = approved_aliases[0] if approved_aliases else ver
                    entries.append({
                        "artifact_name": self.artifact_name,
                        "reference": ref,
                        "version": ver,
                        "aliases": aliases,
                        "digest": getattr(art, "digest", None),
                        "source_kind": "wandb",
                        "metadata": dict(getattr(art, "metadata", {}) or {}),
                        "activation_payload": {"artifact_name": self.artifact_name, "reference": ref},
                    })
        except Exception:
            for ref in self.allowed_refs:
                entries.append({
                    "artifact_name": self.artifact_name,
                    "reference": ref,
                    "version": ref,
                    "aliases": [ref],
                    "source_kind": "wandb",
                    "activation_payload": {"artifact_name": self.artifact_name, "reference": ref},
                })
        return entries

    def resolve(self, artifact_name: str, reference: str) -> ResolvedArtifact:
        validate_artifact_reference(
            artifact_name=artifact_name,
            reference=reference,
            expected_artifact_name=self.artifact_name,
            allowed_refs=self.allowed_refs,
            allow_latest=self.allow_latest,
        )

        self.cache_root.mkdir(parents=True, exist_ok=True)
        stage_dir = self.cache_root / artifact_name / f".staging_{_safe_cache_slug(reference)}_{os.getpid()}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)

        try:
            api = self._build_api()
            qpath = self._qualified_path(artifact_name, reference)
            artifact = api.artifact(qpath, type="model")
            dl_dir = Path(artifact.download(root=str(stage_dir)))
            if hasattr(artifact, "verify"):
                artifact.verify(str(dl_dir))

            ver = str(getattr(artifact, "version", reference))
            digest = str(getattr(artifact, "digest", ver))
            aliases = [str(a) for a in (getattr(artifact, "aliases", []) or [])]
            meta = dict(getattr(artifact, "metadata", {}) or {})

            # Locate exported payload directory cleanly (root or nested model_export/)
            src_payload = dl_dir if (dl_dir / "artifact_manifest.json").exists() else (dl_dir / "model_export")
            if not (src_payload / "artifact_manifest.json").exists():
                raise ArtifactResolutionError(
                    f"Downloaded W&B artifact '{qpath}' is missing artifact_manifest.json."
                )

            final_dir = self.cache_root / artifact_name / _safe_cache_slug(f"{ver}_{digest[:12]}")
            tmp_final = final_dir.with_name(f".{final_dir.name}.{os.getpid()}.tmp")
            if tmp_final.exists():
                shutil.rmtree(tmp_final, ignore_errors=True)
            shutil.copytree(src_payload, tmp_final)
            if final_dir.exists():
                shutil.rmtree(final_dir, ignore_errors=True)
            tmp_final.rename(final_dir)

            return ResolvedArtifact(
                artifact_name=artifact_name,
                reference=reference,
                version=ver,
                digest=digest,
                aliases=aliases,
                source_kind="wandb",
                path=final_dir,
                metadata=meta,
            )
        except ArtifactResolutionError:
            raise
        except Exception as exc:
            raise ArtifactResolutionError(f"Failed to fetch W&B artifact '{artifact_name}:{reference}': {exc}") from exc
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    def verify(self, artifact_dir: Path, resolved: Optional[ResolvedArtifact] = None) -> bool:
        return (Path(artifact_dir) / "artifact_manifest.json").exists()

    def sync_replay_bundle(
        self,
        replay_dir: Path,
        artifact_name: str = "infera-replay-bundle",
        reference: str = "latest-replay",
        overwrite: bool = False,
    ) -> Optional[Path]:
        """Download and populate local replay_bundle directory from a pinned W&B dataset artifact."""
        target = Path(replay_dir)
        if not overwrite and (target / "replay_index.json").exists():
            return target
        ref = str(reference).strip()
        aname = str(artifact_name).strip()
        if not aname or not ref:
            raise ArtifactResolutionError("Replay artifact name and reference must be non-empty.")
        if ref == "latest" and not self.allow_latest:
            raise ArtifactResolutionError("Unpinned 'latest' replay reference is disabled when WANDB_ALLOW_LATEST=false.")

        self.cache_root.mkdir(parents=True, exist_ok=True)
        stage_dir = self.cache_root / f".replay_staging_{_safe_cache_slug(aname)}_{os.getpid()}"
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            api = self._build_api()
            qpath = self._qualified_path(aname, ref)
            artifact = api.artifact(qpath, type="dataset")
            dl_dir = Path(artifact.download(root=str(stage_dir)))
            src_payload = dl_dir if (dl_dir / "replay_index.json").exists() else (dl_dir / "replay_bundle")
            if not (src_payload / "replay_index.json").exists():
                raise ArtifactResolutionError(
                    f"Downloaded W&B replay artifact '{qpath}' is missing replay_index.json."
                )
            tmp_target = target.parent / f".tmp_{target.name}_{os.getpid()}"
            if tmp_target.exists():
                shutil.rmtree(tmp_target, ignore_errors=True)
            shutil.copytree(src_payload, tmp_target)
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            tmp_target.rename(target)
            return target
        except ArtifactResolutionError:
            raise
        except Exception as exc:
            raise ArtifactResolutionError(f"Failed to sync W&B replay bundle '{aname}:{ref}': {exc}") from exc
        finally:
            if stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)
