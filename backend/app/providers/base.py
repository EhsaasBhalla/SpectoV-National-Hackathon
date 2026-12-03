"""Model artifact provider abstraction and exception types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class ArtifactRefRejectedError(ValueError):
    """Raised when an artifact name/reference violates allowlist or latest rules."""


class ArtifactResolutionError(RuntimeError):
    """Raised when retrieving or verifying an artifact from a provider fails."""


_VERSION_PATTERN = re.compile(r"^v\d+$")
_SAFE_REF_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")


def validate_artifact_reference(
    artifact_name: str,
    reference: str,
    expected_artifact_name: str,
    allowed_refs: Tuple[str, ...],
    allow_latest: bool,
) -> None:
    """Enforce artifact name/reference allowlist and block disallowed 'latest' or path traversal."""
    if not artifact_name or artifact_name != expected_artifact_name:
        raise ArtifactRefRejectedError(
            f"Artifact '{artifact_name}' is not approved; expected '{expected_artifact_name}'."
        )
    if not reference or not _SAFE_REF_PATTERN.match(reference) or ".." in reference or "/" in reference or "\\" in reference:
        raise ArtifactRefRejectedError(f"Invalid artifact reference syntax: '{reference}'.")

    ref_low = reference.lower()
    if ref_low == "latest":
        if not allow_latest:
            raise ArtifactRefRejectedError("Reference 'latest' is disabled unless WANDB_ALLOW_LATEST=true.")
        return

    if reference in allowed_refs or _VERSION_PATTERN.match(reference):
        return

    raise ArtifactRefRejectedError(
        f"Artifact reference '{reference}' is not in approved refs {list(allowed_refs)} or pinned versions (v<N>)."
    )


@dataclass(frozen=True)
class ResolvedArtifact:
    artifact_name: str
    reference: str
    version: str
    digest: str
    aliases: List[str]
    source_kind: str  # "local" | "wandb" | "local_fallback"
    path: Path
    metadata: Dict[str, Any] = field(default_factory=dict)


class ModelArtifactProvider(ABC):
    """Abstract interface separating artifact storage backend from lifecycle validation."""

    @abstractmethod
    def list_allowed_models(self) -> List[Dict[str, Any]]:
        """List approved artifacts/references visible from this provider."""

    @abstractmethod
    def resolve(self, artifact_name: str, reference: str) -> ResolvedArtifact:
        """Resolve an approved reference into a verified local directory."""

    @abstractmethod
    def verify(self, artifact_dir: Path, resolved: Optional[ResolvedArtifact] = None) -> bool:
        """Verify provider-level artifact integrity if supported."""
