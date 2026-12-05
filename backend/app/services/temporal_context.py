"""Rolling per-session temporal context, outage reconstruction memory, and revalidation calibration store."""

from __future__ import annotations

from collections import deque
import threading
from typing import Any, Deque, Dict, List, Tuple

from app.services._cache import BoundedLRU


class TemporalContextStore:
    """
    Maintains bounded rolling per-(session, drive) observation snapshots, pending outage reconstructions,
    and per-sensor revalidation calibration statistics.
    """

    def __init__(self, session_lru_max: int = 256, window_size: int = 12):
        self._lock = threading.RLock()
        self._window_size = max(3, int(window_size))
        self._history: BoundedLRU[Tuple[str, str], Deque[Dict[str, Any]]] = BoundedLRU(max_size=session_lru_max)
        self._pending_reconstructions: BoundedLRU[Tuple[str, str], Dict[str, Dict[str, Any]]] = BoundedLRU(
            max_size=session_lru_max
        )
        self._pending_latents: BoundedLRU[Tuple[str, str], Dict[str, Any]] = BoundedLRU(
            max_size=session_lru_max
        )
        self._calibration_residuals: BoundedLRU[Tuple[str, str], Dict[str, Dict[str, Any]]] = BoundedLRU(
            max_size=session_lru_max
        )

    def clear(self) -> None:
        with self._lock:
            self._history.clear()
            self._pending_reconstructions.clear()
            self._pending_latents.clear()
            self._calibration_residuals.clear()

    def get_context(self, session_key: str, drive_id: str) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        key = (str(session_key or "default"), str(drive_id or "default"))
        with self._lock:
            hist = list(self._history.get(key) or ())
            pending = dict(self._pending_reconstructions.get(key) or {})
            cal_res = dict(self._calibration_residuals.get(key) or {})
        return hist, pending, cal_res

    def get_pending_latents(self, session_key: str, drive_id: str) -> Dict[str, Any]:
        key = (str(session_key or "default"), str(drive_id or "default"))
        with self._lock:
            return dict(self._pending_latents.get(key) or {})

    def record_observation(
        self,
        session_key: str,
        drive_id: str,
        sample_id: str,
        timestamp: float,
        descriptors: Dict[str, Dict[str, Any]],
        reconstructed_modalities: Dict[str, Dict[str, Any]],
        predicted_latents: Optional[Dict[str, Any]] = None,
    ) -> None:
        key = (str(session_key or "default"), str(drive_id or "default"))
        with self._lock:
            dq = self._history.get(key)
            if dq is None:
                dq = deque(maxlen=self._window_size)
            # Replace top entry if same sample_id re-run repeatedly so history retains distinct frame trajectory
            if dq and dq[-1].get("sample_id") == sample_id:
                dq[-1] = {"sample_id": sample_id, "timestamp": timestamp, "descriptors": descriptors}
            else:
                dq.append({"sample_id": sample_id, "timestamp": timestamp, "descriptors": descriptors})
            self._history.put(key, dq)

            pending = dict(self._pending_reconstructions.get(key) or {})
            p_lat = dict(self._pending_latents.get(key) or {})
            for sid, rec in reconstructed_modalities.items():
                if rec.get("reconstructable"):
                    pending[sid] = rec
                    if predicted_latents and sid in predicted_latents:
                        p_lat[sid] = predicted_latents[sid]
            self._pending_reconstructions.put(key, pending)
            self._pending_latents.put(key, p_lat)

    def consume_revalidations(
        self,
        session_key: str,
        drive_id: str,
        sensor_ids: List[str],
        revalidation_results: Dict[str, Dict[str, Any]],
    ) -> None:
        key = (str(session_key or "default"), str(drive_id or "default"))
        with self._lock:
            pending = dict(self._pending_reconstructions.get(key) or {})
            p_lat = dict(self._pending_latents.get(key) or {})
            cal_res = dict(self._calibration_residuals.get(key) or {})
            for sid in sensor_ids:
                pending.pop(sid, None)
                p_lat.pop(sid, None)
                rev = revalidation_results.get(sid)
                if rev is not None:
                    prev = cal_res.get(sid, {"ema_error": 0.0, "recalibration_gain": 1.0, "validated_count": 0})
                    err = float(rev.get("reconstruction_mae", 0.0))
                    new_ema = round(0.5 * float(prev["ema_error"]) + 0.5 * err, 4) if prev["validated_count"] else round(err, 4)
                    cal_res[sid] = {
                        "ema_error": new_ema,
                        "recalibration_gain": float(rev.get("recalibration_gain", 1.0)),
                        "validated_count": int(prev["validated_count"]) + 1,
                        "last_agreement": float(rev.get("pattern_agreement", 1.0)),
                    }
            self._pending_reconstructions.put(key, pending)
            self._pending_latents.put(key, p_lat)
            self._calibration_residuals.put(key, cal_res)
