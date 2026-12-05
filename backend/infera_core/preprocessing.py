"""Shard loading and resilient post-health normalization delegated to ModalityHandlerRegistry."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import torch

from infera_core.constants import SYNC_ELIGIBILITY_WEIGHT
from infera_core.domains.pack import DomainPack
from infera_core.domains.registry import get_default_domain_registry
from infera_core.modalities.handlers import ModalityHandlerRegistry, get_default_modality_registry


def load_shard_tensors(
    shard_path: Path,
    *,
    domain_pack: Optional[DomainPack] = None,
    modality_registry: Optional[ModalityHandlerRegistry] = None,
) -> Dict[str, np.ndarray]:
    """Load an exported replay .npz shard via active DomainPack and ModalityHandlerRegistry."""
    if not shard_path.exists():
        raise FileNotFoundError(f"Missing sample shard: {shard_path}")
    pack = domain_pack or get_default_domain_registry().get("cmht")
    mreg = modality_registry or get_default_modality_registry()

    with np.load(shard_path) as npz:
        raw = {k: npz[k].copy() for k in npz.files}

    out: Dict[str, np.ndarray] = {}
    for spec in pack.modality_specs:
        handler = mreg.get(spec.handler_type)
        out.update(handler.coerce_raw(raw, spec))
    return out


def prepare_model_batch(
    raw_tensors: Dict[str, np.ndarray],
    health_info: Dict[str, Dict[str, Any]],
    norm_stats: Dict[str, Any],
    device: torch.device,
    target_image_size: Optional[int] = None,
    *,
    domain_pack: Optional[DomainPack] = None,
    modality_registry: Optional[ModalityHandlerRegistry] = None,
) -> Dict[str, torch.Tensor]:
    """Normalize tensors cleanly via registered ModalityHandlers for PyTorch inference."""
    pack = domain_pack or get_default_domain_registry().get("cmht")
    mreg = modality_registry or get_default_modality_registry()

    batch: Dict[str, torch.Tensor] = {}
    for spec in pack.modality_specs:
        handler = mreg.get(spec.handler_type)
        batch.update(handler.normalize_for_model(raw_tensors, norm_stats, device, target_image_size, spec))

    avail_vec = [1.0 if health_info[s]["available"] else 0.0 for s in pack.sensor_order]
    sync_vec = [
        SYNC_ELIGIBILITY_WEIGHT.get(str(health_info[s]["synchrony_grade"]).upper(), 0.0)
        * (1.0 if health_info[s]["available"] else 0.0)
        for s in pack.sensor_order
    ]
    qual_vec = [float(health_info[s]["quality"]) for s in pack.sensor_order]
    delta_vec = [min((health_info[s]["delta_ms"] or 0.0) / 100.0, 5.0) for s in pack.sensor_order]
    health_mat = np.stack([health_info[s]["health_feats"] for s in pack.sensor_order], axis=0)

    batch.update(
        {
            "avail_mask": torch.tensor([avail_vec], dtype=torch.float32, device=device),
            "sync_elig": torch.tensor([sync_vec], dtype=torch.float32, device=device),
            "quality": torch.tensor([qual_vec], dtype=torch.float32, device=device),
            "delta_t": torch.tensor([delta_vec], dtype=torch.float32, device=device),
            "health_feats": torch.from_numpy(health_mat[None]).float().to(device),
        }
    )
    return batch
