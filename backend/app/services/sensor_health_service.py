"""Runtime sensor health evaluation service with bounded per-session frozen-frame memory."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from app.services._cache import BoundedLRU
from app.services.replay_service import ReplayService, canonicalize_corruption_spec
from infera_core.constants import SENSOR_ORDER, canonical_sensor_name
from infera_core.health import apply_sensor_corruption, compute_sensor_health_and_quality


class SensorHealthService:
    """
    Assesses 6-stream sensor health prior to normalization while maintaining a bounded
    per-(session, drive) LRU cache of preceding observations for real-time freeze detection.
    """

    def __init__(self, replay_service: ReplayService, session_lru_max: int = 256):
        self.replay = replay_service
        self._prev_cache: BoundedLRU[Tuple[str, str], Tuple[str, Dict[str, np.ndarray]]] = BoundedLRU(
            max_size=session_lru_max
        )

    def clear_history(self) -> None:
        self._prev_cache.clear()

    @staticmethod
    def normalize_forced_unavailable(
        availability_mask: Optional[Dict[str, Any]] = None,
        failure_mask: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, bool], Dict[str, bool]]:
        """
        Accept either ``availability_mask`` (False => disabled) or ``failure_mask`` (True => failed)
        using canonical or alias sensor names (e.g. ``radar`` -> ``radar_cmht``).

        Returns:
            ``(forced_unavailable, requested_availability_mask)`` over canonical ``SENSOR_ORDER``.
        """
        forced_unavailable: Dict[str, bool] = {s: False for s in SENSOR_ORDER}
        if availability_mask:
            for k, val in availability_mask.items():
                canon = canonical_sensor_name(k)
                if canon in forced_unavailable and not bool(val):
                    forced_unavailable[canon] = True
        if failure_mask:
            for k, val in failure_mask.items():
                canon = canonical_sensor_name(k)
                if canon in forced_unavailable and bool(val):
                    forced_unavailable[canon] = True

        requested_availability = {s: not forced_unavailable[s] for s in SENSOR_ORDER}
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
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        """Load shard tensors, inject optional deterministic fault, and evaluate pre-norm sensor health."""
        entry = self.replay.get_sample_entry(sample_id)
        elig_row = self.replay.build_elig_row(entry)
        clean_corr = canonicalize_corruption_spec(corruption_spec)

        tensors = self.replay.load_sample_tensors(sample_id, copy=bool(clean_corr))
        applied_corr: Dict[str, Dict[str, Any]] = {}
        if clean_corr:
            tensors, applied_corr = apply_sensor_corruption(tensors, clean_corr, seed=int(seed))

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
        )

        if update_prev and not clean_corr:
            self._prev_cache.put(cache_key, (entry["sample_id"], tensors))

        return tensors, health_info, applied_corr
