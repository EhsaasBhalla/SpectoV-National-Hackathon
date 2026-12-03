"""Checksum and file-completeness verification for INFERA model export directories."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Tuple


REQUIRED_ARTIFACT_FILES: Tuple[str, ...] = (
    "model_state.pt",
    "model_config.json",
    "model_contract.json",
    "sensor_schema.json",
    "normalization.json",
    "health_thresholds.json",
    "calibration.json",
    "class_mapping.json",
    "metrics_summary.json",
    "model_card.md",
    "artifact_manifest.json",
)


class ArtifactVerificationError(RuntimeError):
    """Raised when required files are missing or SHA-256 digests mismatch."""


def compute_sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


class ArtifactVerifier:
    """Verify presence and SHA-256 integrity of all exported INFERA contract artifacts."""

    def verify(self, artifact_dir: Path) -> Dict[str, Any]:
        root = Path(artifact_dir)
        if not root.is_dir():
            raise ArtifactVerificationError(f"Artifact directory does not exist: {root}")

        missing = [fn for fn in REQUIRED_ARTIFACT_FILES if not (root / fn).is_file()]
        if missing:
            raise ArtifactVerificationError(f"Artifact missing required files {missing} in {root}")

        manifest_path = root / "artifact_manifest.json"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ArtifactVerificationError(f"Invalid artifact_manifest.json: {exc}") from exc

        checksums = manifest.get("files")
        if not isinstance(checksums, dict) or not checksums:
            raise ArtifactVerificationError("artifact_manifest.json is missing a 'files' checksum table.")

        for rel_name, expected_hash in checksums.items():
            target = (root / str(rel_name)).resolve()
            if root.resolve() not in target.parents:
                raise ArtifactVerificationError(f"Illegal path entry in manifest: {rel_name}")
            if not target.is_file():
                raise ArtifactVerificationError(f"Checksummed file missing on disk: {rel_name}")
            actual = compute_sha256_file(target)
            if actual != expected_hash:
                raise ArtifactVerificationError(
                    f"SHA-256 checksum mismatch for '{rel_name}': expected {expected_hash}, got {actual}."
                )

        return manifest
