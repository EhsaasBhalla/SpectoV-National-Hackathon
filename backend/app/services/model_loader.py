"""Thread-safe model bundle representation and PyTorch checkpoint loader."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from app.providers.base import ResolvedArtifact
from infera_core.domains.pack import DomainPack
from infera_core.domains.registry import DomainPackRegistry, get_default_domain_registry
from infera_core.models import load_infera_model_from_dir


class ModelLoadError(RuntimeError):
    """Raised when loading exported weights into INFERA architectures fails."""


@dataclass(frozen=True)
class LoadedModelBundle:
    model: nn.Module
    device: torch.device
    resolved: ResolvedArtifact
    model_config: Dict[str, Any]
    model_contract: Dict[str, Any]
    sensor_schema: Dict[str, Any]
    normalization: Dict[str, Any]
    health_thresholds: Dict[str, Any]
    calibration: Dict[str, Any]
    class_mapping: Dict[str, Any]
    metrics_summary: Dict[str, Any]
    artifact_manifest: Dict[str, Any]
    model_card: str
    loaded_at_utc: str
    model_ref: str
    calibration_ref: str
    domain_id: str
    domain_pack: DomainPack


class ModelLoader:
    """Load an exported artifact directory into an immutable LoadedModelBundle."""

    def __init__(
        self,
        device: torch.device | None = None,
        domain_registry: Optional[DomainPackRegistry] = None,
    ):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.domain_registry = domain_registry or get_default_domain_registry()

    def load(self, resolved: ResolvedArtifact) -> LoadedModelBundle:
        root = Path(resolved.path)
        try:
            model = load_infera_model_from_dir(root, self.device)
            model.eval()
            model_config = json.loads((root / "model_config.json").read_text(encoding="utf-8"))
            model_contract = json.loads((root / "model_contract.json").read_text(encoding="utf-8"))
            sensor_schema = json.loads((root / "sensor_schema.json").read_text(encoding="utf-8"))
            normalization = json.loads((root / "normalization.json").read_text(encoding="utf-8"))
            health_thresholds = json.loads((root / "health_thresholds.json").read_text(encoding="utf-8"))
            calibration = json.loads((root / "calibration.json").read_text(encoding="utf-8"))
            class_mapping = json.loads((root / "class_mapping.json").read_text(encoding="utf-8"))
            metrics_summary = json.loads((root / "metrics_summary.json").read_text(encoding="utf-8"))
            artifact_manifest = json.loads((root / "artifact_manifest.json").read_text(encoding="utf-8"))
            model_card = (root / "model_card.md").read_text(encoding="utf-8")
            domain_pack = self.domain_registry.resolve_from_contract(model_contract, sensor_schema=sensor_schema)
        except Exception as exc:
            raise ModelLoadError(f"Failed loading model bundle from {root}: {exc}") from exc

        cal_ver = str(calibration.get("calibration_version", "calibration-v1"))
        ref_str = f"{resolved.artifact_name}:{resolved.version}"
        return LoadedModelBundle(
            model=model,
            device=self.device,
            resolved=resolved,
            model_config=model_config,
            model_contract=model_contract,
            sensor_schema=sensor_schema,
            normalization=normalization,
            health_thresholds=health_thresholds,
            calibration=calibration,
            class_mapping=class_mapping,
            metrics_summary=metrics_summary,
            artifact_manifest=artifact_manifest,
            model_card=model_card,
            loaded_at_utc=datetime.now(timezone.utc).isoformat(),
            model_ref=ref_str,
            calibration_ref=f"{cal_ver}:T={calibration.get('temperature')}",
            domain_id=domain_pack.domain_id,
            domain_pack=domain_pack,
        )
