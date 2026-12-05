"""Runtime sensor health evaluation service with bounded per-session frozen-frame memory."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from app.services._cache import BoundedLRU
from app.services.replay_service import ReplayService, canonicalize_corruption_spec
from infera_core.domains.pack import DomainPack
from infera_core.domains.registry import DomainPackRegistry, get_default_domain_registry
from infera_core.health import apply_sensor_corruption, compute_sensor_health_and_quality
from infera_core.modalities.handlers import ModalityHandlerRegistry, get_default_modality_registry


class SensorHealthService:
    """
    Assesses stream sensor health prior to normalization while maintaining a bounded
    per-(session, sequence) LRU cache of preceding observations for real-time freeze detection.
    """

    def __init__(
        self,
        replay_service: ReplayService,
        session_lru_max: int = 256,
        domain_registry: Optional[DomainPackRegistry] = None,
        modality_registry: Optional[ModalityHandlerRegistry] = None,
    ):
        self.replay = replay_service
        self.domain_registry = domain_registry or get_default_domain_registry()
        self.modality_registry = modality_registry or get_default_modality_registry()
        self._prev_cache: BoundedLRU[Tuple[str, str], Tuple[str, Dict[str, np.ndarray]]] = BoundedLRU(
            max_size=session_lru_max
        )

    def clear_history(self) -> None:
        self._prev_cache.clear()

    @staticmethod
    def normalize_forced_unavailable(
        availability_mask: Optional[Dict[str, Any]] = None,
        failure_mask: Optional[Dict[str, Any]] = None,
        *,
        domain_pack: Optional[DomainPack] = None,
    ) -> Tuple[Dict[str, bool], Dict[str, bool]]:
        """
        Accept either ``availability_mask`` (False => disabled) or ``failure_mask`` (True => failed)
        using canonical or alias sensor names for the active DomainPack.
        """
        pack = domain_pack or get_default_domain_registry().get("cmht")
        forced_unavailable: Dict[str, bool] = {s: False for s in pack.sensor_order}
        if availability_mask:
            for k, val in availability_mask.items():
                canon = pack.canonical_sensor_name(k)
                if canon in forced_unavailable and not bool(val):
                    forced_unavailable[canon] = True
        if failure_mask:
            for k, val in failure_mask.items():
                canon = pack.canonical_sensor_name(k)
                if canon in forced_unavailable and bool(val):
                    forced_unavailable[canon] = True

        requested_availability = {s: not forced_unavailable[s] for s in pack.sensor_order}
        return forced_unavailable, requested_availability

    def assess_sample(
        self,
        sample_id: str,
        health_cfg: Dict[str, Any],
        forced_unavailable: Optional[Dict[str, bool]] = None,
        corruption_spec: Optional[Dict[str, Any]] = None,
        session_key: str = "default",
        seed: int = 42,
        update_prev: bool = True,
        *,
        domain_pack: Optional[DomainPack] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        """Load shard tensors, inject optional deterministic fault, and evaluate pre-norm sensor health."""
        pack = self.replay.get_domain_pack(domain_pack)
        entry = self.replay.get_sample_entry(sample_id)
        elig_row = self.replay.build_elig_row(entry, domain_pack=pack)
        clean_corr = canonicalize_corruption_spec(corruption_spec, domain_pack=pack)

        tensors = self.replay.load_sample_tensors(sample_id, copy=bool(clean_corr), domain_pack=pack)
        applied_corr: Dict[str, Dict[str, Any]] = {}
        if clean_corr:
            tensors, applied_corr = apply_sensor_corruption(
                tensors,
                clean_corr,
                seed=int(seed),
                domain_pack=pack,
                modality_registry=self.modality_registry,
            )

        cache_key = (str(session_key or "default"), entry["drive_id"])
        prev_record = self._prev_cache.get(cache_key)
        prev_tensors = (
            prev_record[1]
            if (prev_record is not None and prev_record[0] != entry["sample_id"])
            else None
        )

        health_info = compute_sensor_health_and_quality(
            sample_tensors=tensors,
            elig_row=elig_row,
            health_cfg=health_cfg,
            forced_unavailable=forced_unavailable,
            prev_tensors=prev_tensors,
            domain_pack=pack,
            modality_registry=self.modality_registry,
        )

        if update_prev and not clean_corr:
            self._prev_cache.put(cache_key, (entry["sample_id"], tensors))

        return tensors, health_info, applied_corr
