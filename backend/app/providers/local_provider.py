"""Local filesystem artifact provider supporting single export dirs and versioned catalogs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.providers.base import (
    ArtifactResolutionError,
    ModelArtifactProvider,
    ResolvedArtifact,
    validate_artifact_reference,
)


class LocalArtifactProvider(ModelArtifactProvider):
    """
    Resolves INFERA model artifacts from local disk.

    Supports either:
    1) A direct `model_export/` directory containing `artifact_manifest.json`, or
    2) A versioned catalog root containing `versions/<ref_or_version>/` and optional `aliases.json`.
    """

    def __init__(
        self,
        root_dir: Path,
        expected_artifact_name: str = "infera-model",
        allowed_refs: Tuple[str, ...] = ("production", "best-validation", "candidate", "staging", "v2-masked-latent", "v3-grandmaster"),
        allow_latest: bool = False,
        default_ref: str = "candidate",
    ):
        self.root_dir = Path(root_dir)
        self.expected_artifact_name = expected_artifact_name
        self.allowed_refs = allowed_refs
        self.allow_latest = allow_latest
        self.default_ref = default_ref

    def _is_direct_export(self) -> bool:
        return (self.root_dir / "artifact_manifest.json").exists()

    def _load_aliases(self) -> Dict[str, str]:
        aliases_path = self.root_dir / "aliases.json"
        if aliases_path.exists():
            data = json.loads(aliases_path.read_text(encoding="utf-8"))
            return {str(k): str(v) for k, v in data.items()}
        return {}

    def _baseline_export_dir(self) -> Optional[Path]:
        sibling = self.root_dir.parent / "model_export_baseline"
        if sibling != self.root_dir and (sibling / "artifact_manifest.json").exists():
            return sibling
        return None

    def list_allowed_models(self) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        if self._is_direct_export():
            manifest = json.loads((self.root_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
            contract = json.loads((self.root_dir / "model_contract.json").read_text(encoding="utf-8")) if (self.root_dir / "model_contract.json").exists() else {}
            entries.append({
                "artifact_name": self.expected_artifact_name,
                "reference": self.default_ref,
                "version": str(manifest.get("version_tag", "local-v1")),
                "aliases": [self.default_ref, "production"] if self.default_ref != "production" else ["production"],
                "source_kind": "local",
                "dataset_profiles": contract.get("dataset_profiles", []),
                "activation_payload": {"artifact_name": self.expected_artifact_name, "reference": self.default_ref},
            })
            baseline_dir = self._baseline_export_dir()
            if baseline_dir is not None:
                b_man = json.loads((baseline_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
                b_con = json.loads((baseline_dir / "model_contract.json").read_text(encoding="utf-8")) if (baseline_dir / "model_contract.json").exists() else {}
                b_ref = "staging" if "staging" in self.allowed_refs else self.default_ref
                entries.append({
                    "artifact_name": self.expected_artifact_name,
                    "reference": b_ref,
                    "version": str(b_man.get("version_tag", "v1-ensemble-dev")),
                    "aliases": [b_ref, "best-validation"],
                    "source_kind": "local",
                    "dataset_profiles": b_con.get("dataset_profiles", []),
                    "activation_payload": {"artifact_name": self.expected_artifact_name, "reference": b_ref},
                })
            return entries

        versions_dir = self.root_dir / "versions"
        if not versions_dir.exists():
            return entries

        aliases = self._load_aliases()
        rev_aliases: Dict[str, List[str]] = {}
        for al, ver in aliases.items():
            rev_aliases.setdefault(ver, []).append(al)

        for vdir in sorted([p for p in versions_dir.iterdir() if p.is_dir()]):
            if not (vdir / "artifact_manifest.json").exists():
                continue
            ver = vdir.name
            contract = json.loads((vdir / "model_contract.json").read_text(encoding="utf-8")) if (vdir / "model_contract.json").exists() else {}
            ver_aliases = rev_aliases.get(ver, [])
            ref = ver if ver in self.allowed_refs else (ver_aliases[0] if ver_aliases else ver)
            entries.append({
                "artifact_name": self.expected_artifact_name,
                "reference": ref,
                "version": ver,
                "aliases": ver_aliases,
                "source_kind": "local",
                "dataset_profiles": contract.get("dataset_profiles", []),
                "activation_payload": {"artifact_name": self.expected_artifact_name, "reference": ref},
            })
        return entries

    def resolve(self, artifact_name: str, reference: str) -> ResolvedArtifact:
        validate_artifact_reference(
            artifact_name=artifact_name,
            reference=reference,
            expected_artifact_name=self.expected_artifact_name,
            allowed_refs=self.allowed_refs,
            allow_latest=self.allow_latest,
        )

        if self._is_direct_export():
            if reference not in (self.default_ref, "v1", *self.allowed_refs):
                raise ArtifactResolutionError(f"Local export does not match requested reference '{reference}'.")
            baseline_dir = self._baseline_export_dir()
            export_dir = (
                baseline_dir
                if (baseline_dir is not None and reference in ("staging", "best-validation"))
                else self.root_dir
            )
            manifest = json.loads((export_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
            ver = str(manifest.get("version_tag", "local-v1"))
            return ResolvedArtifact(
                artifact_name=artifact_name,
                reference=reference,
                version=ver,
                digest=str(manifest.get("split_manifest_hash") or ver),
                aliases=[reference],
                source_kind="local",
                path=export_dir,
                metadata=manifest,
            )

        versions_dir = self.root_dir / "versions"
        aliases = self._load_aliases()
        resolved_ver = aliases.get(reference, reference)
        target = versions_dir / resolved_ver
        if not target.exists() or not (target / "artifact_manifest.json").exists():
            raise ArtifactResolutionError(
                f"Local artifact '{artifact_name}:{reference}' not found under {versions_dir}."
            )
        manifest = json.loads((target / "artifact_manifest.json").read_text(encoding="utf-8"))
        matched_aliases = [al for al, v in aliases.items() if v == resolved_ver]
        return ResolvedArtifact(
            artifact_name=artifact_name,
            reference=reference,
            version=resolved_ver,
            digest=str(manifest.get("split_manifest_hash") or resolved_ver),
            aliases=matched_aliases,
            source_kind="local",
            path=target,
            metadata=manifest,
        )

    def verify(self, artifact_dir: Path, resolved: Optional[ResolvedArtifact] = None) -> bool:
        return (Path(artifact_dir) / "artifact_manifest.json").exists()
