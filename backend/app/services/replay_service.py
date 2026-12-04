"""Indexed held-out replay service with strict path confinement and bounded LRU tensor/preview caches."""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from app.services._cache import BoundedLRU
from infera_core.constants import CORRUPTION_PRESETS, SENSOR_ORDER, canonical_sensor_name
from infera_core.health import apply_sensor_corruption
from infera_core.preprocessing import load_shard_tensors

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")

# Vectorized 5-stop pseudo-thermal colormap anchors (deep indigo -> violet -> crimson -> amber -> hot yellow)
_THERMAL_STOPS = np.array([0.0, 0.25, 0.55, 0.80, 1.0], dtype=np.float32)
_THERMAL_RGB = np.array(
    [
        [11, 7, 36],
        [90, 24, 122],
        [196, 60, 78],
        [245, 158, 11],
        [254, 240, 138],
    ],
    dtype=np.float32,
)


class ReplayError(RuntimeError):
    """Base error raised by ReplayService."""


class ReplayNotFoundError(ReplayError, KeyError):
    """Raised when a requested sample or drive does not exist in the replay index."""


class ReplayAccessError(ReplayError, ValueError):
    """Raised on invalid identifiers or attempted directory traversal outside replay_dir."""


def validate_safe_id(raw: str, kind: str = "identifier") -> str:
    val = str(raw or "").strip()
    if not val or ".." in val or "/" in val or "\\" in val or not SAFE_ID_RE.match(val):
        raise ReplayAccessError(f"Invalid {kind} '{raw}'.")
    return val


def canonicalize_corruption_spec(
    corruption_spec: Optional[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Normalize sensor keys and validate corruption types/severity cleanly."""
    if not corruption_spec:
        return {}
    clean: Dict[str, Dict[str, Any]] = {}
    for raw_sensor, spec in corruption_spec.items():
        canon = canonical_sensor_name(raw_sensor)
        if canon not in SENSOR_ORDER or not isinstance(spec, dict):
            continue
        ctype = str(spec.get("type", "none")).strip().lower()
        if ctype == "none":
            continue
        allowed_types = CORRUPTION_PRESETS.get(canon, [])
        if ctype not in allowed_types:
            raise ReplayAccessError(
                f"Unsupported corruption '{ctype}' for '{canon}'; expected one of {allowed_types}."
            )
        sev = max(1, min(3, int(spec.get("severity", 1))))
        clean[canon] = {"type": ctype, "severity": sev}
    return clean


class ReplayService:
    """
    O(1)/indexed held-out replay catalog, tensor loader, and multimodal preview renderer.

    Never exposes local filesystem paths to API consumers and rejects any traversal
    attempts in both public IDs and manifest shard paths.
    """

    def __init__(
        self,
        replay_dir: Path,
        shard_lru_max: int = 64,
        preview_lru_max: int = 128,
    ):
        self.replay_dir = Path(replay_dir)
        self._replay_root_resolved = self.replay_dir.resolve()
        self._lock = threading.RLock()
        self._index_mtime: Optional[float] = None
        self._contract_version: Optional[str] = None
        self._sample_by_id: Dict[str, Dict[str, Any]] = {}
        self._samples_by_drive: Dict[str, List[Dict[str, Any]]] = {}
        self._sample_pos_in_drive: Dict[str, Tuple[str, int]] = {}
        self._ordered_samples: List[Dict[str, Any]] = []
        self._drives_meta: List[Dict[str, Any]] = []
        self._tensor_cache: BoundedLRU[str, Dict[str, np.ndarray]] = BoundedLRU(shard_lru_max)
        self._preview_cache: BoundedLRU[Tuple[Any, ...], bytes] = BoundedLRU(preview_lru_max)

    def is_available(self) -> bool:
        try:
            self._ensure_loaded()
            return len(self._sample_by_id) > 0
        except Exception:
            return False

    def clear_caches(self) -> None:
        self._tensor_cache.clear()
        self._preview_cache.clear()

    def _index_path(self) -> Path:
        return self.replay_dir / "replay_index.json"

    def _ensure_loaded(self) -> None:
        idx_path = self._index_path()
        if not idx_path.exists():
            with self._lock:
                self._index_mtime = None
                self._sample_by_id.clear()
                self._samples_by_drive.clear()
                self._sample_pos_in_drive.clear()
                self._ordered_samples.clear()
                self._drives_meta.clear()
            return

        mtime = idx_path.stat().st_mtime
        with self._lock:
            if self._index_mtime == mtime and self._sample_by_id:
                return

            payload = json.loads(idx_path.read_text(encoding="utf-8"))
            raw_samples = payload.get("samples", [])
            drives_override = self._load_optional_drives_json()

            by_id: Dict[str, Dict[str, Any]] = {}
            by_drive: Dict[str, List[Dict[str, Any]]] = {}

            for raw in raw_samples:
                sid = validate_safe_id(raw["sample_id"], "sample_id")
                did = validate_safe_id(raw["drive_id"], "drive_id")
                rel_file = str(raw["file"])
                item = dict(raw)
                item["sample_id"] = sid
                item["drive_id"] = did
                item["_resolved_file"] = self._confine_path(rel_file)
                by_id[sid] = item
                by_drive.setdefault(did, []).append(item)

            pos_map: Dict[str, Tuple[str, int]] = {}
            ordered_all: List[Dict[str, Any]] = []
            drives_meta: List[Dict[str, Any]] = []

            for did in sorted(by_drive.keys()):
                rows = by_drive[did]
                rows.sort(key=lambda r: (float(r.get("anchor_timestamp", 0.0)), r["sample_id"]))
                for idx, row in enumerate(rows):
                    pos_map[row["sample_id"]] = (did, idx)
                    ordered_all.append(row)
                drives_meta.append(self._summarize_drive(did, rows, drives_override.get(did, {})))

            self._contract_version = payload.get("contract_version")
            self._sample_by_id = by_id
            self._samples_by_drive = by_drive
            self._sample_pos_in_drive = pos_map
            self._ordered_samples = ordered_all
            self._drives_meta = drives_meta
            self._index_mtime = mtime
            self.clear_caches()

    def _load_optional_drives_json(self) -> Dict[str, Dict[str, Any]]:
        drives_path = self.replay_dir / "drives.json"
        if not drives_path.exists():
            return {}
        try:
            data = json.loads(drives_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): dict(v) for k, v in data.items() if isinstance(v, dict)}
            if isinstance(data, list):
                return {str(d["drive_id"]): dict(d) for d in data if isinstance(d, dict) and "drive_id" in d}
        except Exception:
            pass
        return {}

    def _confine_path(self, rel_path: str) -> Path:
        root = self._replay_root_resolved
        candidate = (root / rel_path).resolve()
        if not candidate.is_relative_to(root):
            raise ReplayAccessError(f"Blocked out-of-root replay shard reference '{rel_path}'.")
        return candidate

    @staticmethod
    def _summarize_drive(did: str, rows: List[Dict[str, Any]], extra: Dict[str, Any]) -> Dict[str, Any]:
        n = len(rows)
        exact6 = sum(
            1
            for r in rows
            if all(r.get("sensor_sync", {}).get(s, {}).get("grade") == "EXACT" for s in SENSOR_ORDER)
        )
        sensor_cov = {
            s: round(
                sum(1 for r in rows if r.get("sensor_sync", {}).get(s, {}).get("eligible", False)) / max(1, n),
                4,
            )
            for s in SENSOR_ORDER
        }
        summary = {
            "drive_id": did,
            "sample_count": n,
            "splits": sorted({str(r.get("split", "test")) for r in rows}),
            "has_recovery_clip": any(bool(r.get("is_recovery_clip", False)) for r in rows),
            "exact_six_count": exact6,
            "exact_six_fraction": round(exact6 / max(1, n), 4),
            "sensor_coverage": sensor_cov,
            "start_timestamp": float(rows[0].get("anchor_timestamp", 0.0)),
            "end_timestamp": float(rows[-1].get("anchor_timestamp", 0.0)),
        }
        for k, v in extra.items():
            if k not in summary and k != "file":
                summary[k] = v
        return summary

    def list_drives(self) -> List[Dict[str, Any]]:
        self._ensure_loaded()
        with self._lock:
            return [dict(d) for d in self._drives_meta]

    def list_samples(
        self,
        drive_id: Optional[str] = None,
        split: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Dict[str, Any]:
        self._ensure_loaded()
        with self._lock:
            if drive_id is not None:
                clean_did = validate_safe_id(drive_id, "drive_id")
                pool = list(self._samples_by_drive.get(clean_did, []))
            else:
                pool = list(self._ordered_samples)
            if split is not None:
                pool = [r for r in pool if str(r.get("split")) == split]
            total = len(pool)
            bounded_limit = max(1, min(int(limit), 500))
            bounded_offset = max(0, int(offset))
            sliced = pool[bounded_offset : bounded_offset + bounded_limit]
            return {
                "total": total,
                "limit": bounded_limit,
                "offset": bounded_offset,
                "samples": [self._public_sample_summary(r) for r in sliced],
            }

    def get_sample_entry(self, sample_id: str) -> Dict[str, Any]:
        self._ensure_loaded()
        clean_sid = validate_safe_id(sample_id, "sample_id")
        with self._lock:
            entry = self._sample_by_id.get(clean_sid)
            if entry is None:
                raise ReplayNotFoundError(f"Replay sample '{clean_sid}' was not found.")
            return dict(entry)

    def get_previous_sample_id(self, sample_id: str) -> Optional[str]:
        self._ensure_loaded()
        clean_sid = validate_safe_id(sample_id, "sample_id")
        with self._lock:
            pos = self._sample_pos_in_drive.get(clean_sid)
            if pos is None:
                return None
            did, idx = pos
            if idx <= 0:
                return None
            return self._samples_by_drive[did][idx - 1]["sample_id"]

    def get_sample_detail(self, sample_id: str) -> Dict[str, Any]:
        entry = self.get_sample_entry(sample_id)
        with self._lock:
            did, idx = self._sample_pos_in_drive[entry["sample_id"]]
            drive_rows = self._samples_by_drive[did]
            prev_sid = drive_rows[idx - 1]["sample_id"] if idx > 0 else None
            next_sid = drive_rows[idx + 1]["sample_id"] if idx + 1 < len(drive_rows) else None

        detail = self._public_sample_summary(entry)
        detail["previous_sample_id"] = prev_sid
        detail["next_sample_id"] = next_sid
        detail["contract_version"] = self._contract_version
        detail["available_streams"] = [
            s for s in SENSOR_ORDER if entry.get("sensor_sync", {}).get(s, {}).get("eligible", False)
        ]
        detail["corruption_presets"] = dict(CORRUPTION_PRESETS)
        return detail

    def get_drive_samples(self, drive_id: str) -> List[Dict[str, Any]]:
        self._ensure_loaded()
        clean_did = validate_safe_id(drive_id, "drive_id")
        with self._lock:
            rows = self._samples_by_drive.get(clean_did)
            if not rows:
                raise ReplayNotFoundError(f"Replay drive '{clean_did}' was not found.")
            return [dict(r) for r in rows]

    def get_recovery_clip(self, drive_id: Optional[str] = None, limit: int = 20) -> Dict[str, Any]:
        self._ensure_loaded()
        with self._lock:
            target_did: Optional[str] = None
            if drive_id is not None:
                target_did = validate_safe_id(drive_id, "drive_id")
            else:
                for d in self._drives_meta:
                    if d.get("has_recovery_clip"):
                        target_did = d["drive_id"]
                        break
                if target_did is None and self._drives_meta:
                    target_did = self._drives_meta[0]["drive_id"]

            if target_did is None or target_did not in self._samples_by_drive:
                raise ReplayNotFoundError("No replay clip is available for recovery simulation.")

            rows = self._samples_by_drive[target_did][: max(1, int(limit))]
            return {
                "clip_drive_id": target_did,
                "sample_count": len(rows),
                "samples": [self._public_sample_summary(r) for r in rows],
            }

    @staticmethod
    def build_elig_row(entry: Dict[str, Any]) -> Dict[str, Any]:
        """Translate replay_index sensor_sync metadata into compute_sensor_health_and_quality's elig_row."""
        sync_map = entry.get("sensor_sync", {}) or {}
        elig_row: Dict[str, Any] = {}
        for s in SENSOR_ORDER:
            if f"{s}_sync_grade" in entry:
                elig_row[f"{s}_sync_grade"] = entry[f"{s}_sync_grade"]
                elig_row[f"{s}_delta_ms"] = entry.get(f"{s}_delta_ms")
                elig_row[f"{s}_eligible"] = bool(entry.get(f"{s}_eligible", False))
            else:
                info = sync_map.get(s, {})
                elig_row[f"{s}_sync_grade"] = info.get("grade", "MISSING")
                elig_row[f"{s}_delta_ms"] = info.get("delta_ms")
                elig_row[f"{s}_eligible"] = bool(info.get("eligible", False))
        return elig_row

    def load_sample_tensors(self, sample_id: str, copy: bool = True) -> Dict[str, np.ndarray]:
        entry = self.get_sample_entry(sample_id)
        shard_path: Path = entry["_resolved_file"]
        cached = self._tensor_cache.get_or_load(entry["sample_id"], lambda: load_shard_tensors(shard_path))
        if copy:
            return {k: v.copy() for k, v in cached.items()}
        return cached

    def render_camera_png(
        self,
        sample_id: str,
        modality: str = "rgb",
        corruption_spec: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> bytes:
        canon = canonical_sensor_name(modality)
        if canon not in ("rgb", "thermal"):
            raise ReplayAccessError(f"Camera PNG preview supports 'rgb' or 'thermal', got '{modality}'.")

        clean_sid = validate_safe_id(sample_id, "sample_id")
        clean_corr = canonicalize_corruption_spec(corruption_spec)
        corr_key = json.dumps(clean_corr, sort_keys=True) if clean_corr else ""
        cache_key = ("png", clean_sid, canon, corr_key, int(seed))

        def _render() -> bytes:
            tensors = self.load_sample_tensors(clean_sid, copy=bool(clean_corr))
            if clean_corr:
                tensors, _ = apply_sensor_corruption(tensors, clean_corr, seed=int(seed))
            if canon == "rgb":
                arr = np.clip(np.nan_to_num(tensors["rgb"], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
                hwc = np.transpose((arr * 255.0).astype(np.uint8), (1, 2, 0))
                img = Image.fromarray(hwc, mode="RGB")
            else:
                arr = np.nan_to_num(tensors["thermal"], nan=0.0, posinf=1.0, neginf=0.0)
                plane = np.clip(arr[0] if arr.ndim == 3 else arr, 0.0, 1.0).astype(np.float32)
                rgb_plane = np.stack(
                    [np.interp(plane, _THERMAL_STOPS, _THERMAL_RGB[:, ch]) for ch in range(3)],
                    axis=-1,
                ).astype(np.uint8)
                img = Image.fromarray(rgb_plane, mode="RGB")

            buf = io.BytesIO()
            img.save(buf, format="PNG", compress_level=4)
            return buf.getvalue()

        return self._preview_cache.get_or_load(cache_key, _render)

    def extract_point_cloud_bev(
        self,
        sample_id: str,
        modality: str = "lidar",
        max_points: int = 2048,
        corruption_spec: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        canon = canonical_sensor_name(modality)
        if canon not in ("lidar", "radar_cmht"):
            raise ReplayAccessError(f"BEV point extraction supports 'lidar' or 'radar_cmht', got '{modality}'.")

        clean_corr = canonicalize_corruption_spec(corruption_spec)
        tensors = self.load_sample_tensors(sample_id, copy=bool(clean_corr))
        if clean_corr:
            tensors, _ = apply_sensor_corruption(tensors, clean_corr, seed=int(seed))

        pts_k = "lidar_pts" if canon == "lidar" else "radar_pts"
        msk_k = "lidar_mask" if canon == "lidar" else "radar_mask"
        valid = tensors[msk_k] > 0.5
        pts = tensors[pts_k][valid]
        total_valid = int(pts.shape[0])

        cap = max(16, int(max_points))
        if total_valid > cap:
            step = max(1, total_valid // cap)
            pts = pts[::step][:cap]

        return {
            "sample_id": validate_safe_id(sample_id, "sample_id"),
            "modality": canon,
            "total_valid_points": total_valid,
            "returned_points": int(pts.shape[0]),
            "channels": ["x", "y", "z", "intensity" if canon == "lidar" else "doppler_v"],
            "bounds": {"x": [-50.0, 50.0], "y": [-50.0, 50.0]},
            "points": [[round(float(v), 3) for v in row] for row in pts],
        }

    def extract_aux_telemetry(
        self,
        sample_id: str,
        corruption_spec: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        clean_corr = canonicalize_corruption_spec(corruption_spec)
        tensors = self.load_sample_tensors(sample_id, copy=bool(clean_corr))
        if clean_corr:
            tensors, _ = apply_sensor_corruption(tensors, clean_corr, seed=int(seed))

        imu = np.nan_to_num(tensors["imu_seq"], nan=0.0, posinf=0.0, neginf=0.0)
        gps = np.nan_to_num(tensors["gps_vec"], nan=0.0, posinf=0.0, neginf=0.0)
        return {
            "sample_id": validate_safe_id(sample_id, "sample_id"),
            "imu": {
                "channels": ["ax", "ay", "az", "gx", "gy", "gz"],
                "steps": int(imu.shape[0]),
                "series": [[round(float(v), 4) for v in row] for row in imu],
                "accel_std_mean": round(float(imu[:, :3].std(axis=0).mean()), 4) if imu.size else 0.0,
            },
            "gps": {
                "channels": ["x", "y", "speed", "heading"],
                "vector": [round(float(v), 4) for v in gps],
            },
        }

    @staticmethod
    def _public_sample_summary(entry: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "sample_id": entry["sample_id"],
            "drive_id": entry["drive_id"],
            "timestamp": float(entry.get("anchor_timestamp", 0.0)),
            "split": str(entry.get("split", "test")),
            "is_recovery_clip": bool(entry.get("is_recovery_clip", False)),
            "sensor_sync": entry.get("sensor_sync", {}),
            "ground_truth": entry.get("ground_truth", {}),
        }
