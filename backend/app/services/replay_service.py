"""Indexed held-out replay service with strict path confinement, DomainPack awareness, and LRU caches."""

from __future__ import annotations

import json
from pathlib import Path
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.services._cache import BoundedLRU
from infera_core.domains.pack import DomainPack
from infera_core.domains.registry import DomainPackRegistry, get_default_domain_registry
from infera_core.health import apply_sensor_corruption
from infera_core.modalities.handlers import ModalityHandlerRegistry, get_default_modality_registry
from infera_core.preprocessing import load_shard_tensors

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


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
    *,
    domain_pack: Optional[DomainPack] = None,
) -> Dict[str, Dict[str, Any]]:
    """Normalize sensor keys and validate corruption types/severity cleanly for any DomainPack."""
    if not corruption_spec:
        return {}
    pack = domain_pack or get_default_domain_registry().get("cmht")
    sensor_set = set(pack.sensor_order)
    presets = pack.corruption_presets
    clean: Dict[str, Dict[str, Any]] = {}
    for raw_sensor, spec in corruption_spec.items():
        canon = pack.canonical_sensor_name(raw_sensor)
        if canon not in sensor_set or not isinstance(spec, dict):
            continue
        ctype = str(spec.get("type", "none")).strip().lower()
        if ctype == "none":
            continue
        allowed_types = presets.get(canon, [])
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
        domain_registry: Optional[DomainPackRegistry] = None,
        modality_registry: Optional[ModalityHandlerRegistry] = None,
        default_domain_id: str = "cmht",
    ):
        self.replay_dir = Path(replay_dir)
        self._replay_root_resolved = self.replay_dir.resolve()
        self.domain_registry = domain_registry or get_default_domain_registry()
        self.modality_registry = modality_registry or get_default_modality_registry()
        self._default_domain_id = default_domain_id
        self._domain_id = default_domain_id

        self._lock = threading.RLock()
        self._index_mtime: Optional[float] = None
        self._contract_version: Optional[str] = None
        self._sample_by_id: Dict[str, Dict[str, Any]] = {}
        self._samples_by_drive: Dict[str, List[Dict[str, Any]]] = {}
        self._sample_pos_in_drive: Dict[str, Tuple[str, int]] = {}
        self._ordered_samples: List[Dict[str, Any]] = []
        self._drives_meta: List[Dict[str, Any]] = []
        self._tensor_cache: BoundedLRU[str, Dict[str, np.ndarray]] = BoundedLRU(shard_lru_max)
        self._preview_cache: BoundedLRU[Tuple[Any, ...], Any] = BoundedLRU(preview_lru_max)

    def get_domain_id(self) -> str:
        try:
            self._ensure_loaded()
        except Exception:
            pass
        return self._domain_id

    def get_domain_pack(self, override_pack: Optional[DomainPack] = None) -> DomainPack:
        if override_pack is not None:
            return override_pack
        did = self.get_domain_id()
        return self.domain_registry.get(did) if self.domain_registry.has(did) else self.domain_registry.get("cmht")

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
                self._domain_id = self._default_domain_id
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
            self._domain_id = str(payload.get("domain_id") or self._default_domain_id)
            if isinstance(payload.get("domain_pack"), dict):
                pack = self.domain_registry.resolve_from_contract(
                    {"domain_id": self._domain_id, "domain_pack": payload["domain_pack"]}
                )
            elif self.domain_registry.has(self._domain_id):
                pack = self.domain_registry.get(self._domain_id)
            else:
                pack = self.domain_registry.get("cmht")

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
                drives_meta.append(self._summarize_drive(did, rows, drives_override.get(did, {}), pack))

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
    def _summarize_drive(
        did: str,
        rows: List[Dict[str, Any]],
        extra: Dict[str, Any],
        pack: Optional[DomainPack] = None,
    ) -> Dict[str, Any]:
        active_pack = pack or get_default_domain_registry().get("cmht")
        sensor_order = active_pack.sensor_order
        n = len(rows)
        exact_all = sum(
            1
            for r in rows
            if all(r.get("sensor_sync", {}).get(s, {}).get("grade") == "EXACT" for s in sensor_order)
        )
        sensor_cov = {
            s: round(
                sum(1 for r in rows if r.get("sensor_sync", {}).get(s, {}).get("eligible", False)) / max(1, n),
                4,
            )
            for s in sensor_order
        }
        summary = {
            "drive_id": did,
            "sample_count": n,
            "splits": sorted({str(r.get("split", "test")) for r in rows}),
            "has_recovery_clip": any(bool(r.get("is_recovery_clip", False)) for r in rows),
            "exact_six_count": exact_all,
            "exact_six_fraction": round(exact_all / max(1, n), 4),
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

    def get_sample_detail(self, sample_id: str, *, domain_pack: Optional[DomainPack] = None) -> Dict[str, Any]:
        pack = self.get_domain_pack(domain_pack)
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
            s for s in pack.sensor_order if entry.get("sensor_sync", {}).get(s, {}).get("eligible", False)
        ]
        detail["corruption_presets"] = pack.corruption_presets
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
    def build_elig_row(entry: Dict[str, Any], *, domain_pack: Optional[DomainPack] = None) -> Dict[str, Any]:
        """Translate replay_index sensor_sync metadata into sensor health elig_row."""
        pack = domain_pack or get_default_domain_registry().get("cmht")
        sync_map = entry.get("sensor_sync", {}) or {}
        elig_row: Dict[str, Any] = {}
        for s in pack.sensor_order:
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

    def load_sample_tensors(
        self,
        sample_id: str,
        copy: bool = True,
        *,
        domain_pack: Optional[DomainPack] = None,
    ) -> Dict[str, np.ndarray]:
        pack = self.get_domain_pack(domain_pack)
        entry = self.get_sample_entry(sample_id)
        shard_path: Path = entry["_resolved_file"]
        cache_key = f"{pack.domain_id}:{entry['sample_id']}"
        cached = self._tensor_cache.get_or_load(
            cache_key,
            lambda: load_shard_tensors(shard_path, domain_pack=pack, modality_registry=self.modality_registry),
        )
        if copy:
            return {k: v.copy() for k, v in cached.items()}
        return cached

    def render_preview(
        self,
        sample_id: str,
        modality: str,
        *,
        max_points: int = 2048,
        corruption_spec: Optional[Dict[str, Any]] = None,
        seed: int = 42,
        domain_pack: Optional[DomainPack] = None,
    ) -> Tuple[str, Any]:
        """Unified preview dispatcher delegating cleanly through DomainPack & ModalityHandlers."""
        pack = self.get_domain_pack(domain_pack)
        clean_sid = validate_safe_id(sample_id, "sample_id")
        mod_raw = str(modality or "").strip().lower()

        aux_cfg = pack.aux_preview_group
        if aux_cfg and mod_raw in tuple(aux_cfg.get("aliases", ())):
            target = pack.canonical_sensor_name(mod_raw) if mod_raw in pack.aliases else str(aux_cfg["primary"])
            clean_corr = canonicalize_corruption_spec(corruption_spec, domain_pack=pack)
            tensors = self.load_sample_tensors(clean_sid, copy=bool(clean_corr), domain_pack=pack)
            if clean_corr:
                tensors, _ = apply_sensor_corruption(
                    tensors, clean_corr, seed=int(seed), domain_pack=pack, modality_registry=self.modality_registry
                )
            p_spec = pack.get_modality(str(aux_cfg["primary"]))
            s_spec = pack.get_modality(str(aux_cfg["secondary"]))
            p_arr = np.nan_to_num(tensors[p_spec.tensor_key], nan=0.0, posinf=0.0, neginf=0.0)
            s_arr = np.nan_to_num(tensors[s_spec.tensor_key], nan=0.0, posinf=0.0, neginf=0.0)
            return "application/json", {
                "sample_id": clean_sid,
                "imu": {
                    "channels": list(p_spec.channels) or ["ax", "ay", "az", "gx", "gy", "gz"],
                    "steps": int(p_arr.shape[0]),
                    "series": [[round(float(v), 4) for v in row] for row in p_arr],
                    "accel_std_mean": round(float(p_arr[:, :3].std(axis=0).mean()), 4) if p_arr.size else 0.0,
                },
                "gps": {
                    "channels": list(s_spec.channels) or ["x", "y", "speed", "heading"],
                    "vector": [round(float(v), 4) for v in s_arr],
                },
            }

        canon = pack.canonical_sensor_name(mod_raw)
        try:
            spec = pack.get_modality(canon)
        except KeyError as exc:
            raise ReplayAccessError(f"Unsupported preview modality '{modality}' for domain '{pack.domain_id}'.") from exc

        clean_corr = canonicalize_corruption_spec(corruption_spec, domain_pack=pack)
        corr_key = json.dumps(clean_corr, sort_keys=True) if clean_corr else ""
        cache_key = ("preview", pack.domain_id, clean_sid, canon, corr_key, int(seed), int(max_points) if spec.handler_type == "point_cloud_4d" else 0)

        def _render() -> Tuple[str, Any]:
            tensors = self.load_sample_tensors(clean_sid, copy=bool(clean_corr), domain_pack=pack)
            if clean_corr:
                tensors, _ = apply_sensor_corruption(
                    tensors, clean_corr, seed=int(seed), domain_pack=pack, modality_registry=self.modality_registry
                )
            ctype, body = self.modality_registry.get(spec.handler_type).render_preview(
                tensors, spec, max_points=max_points
            )
            if isinstance(body, dict) and "sample_id" not in body:
                body = {"sample_id": clean_sid, **body}
            return ctype, body

        return self._preview_cache.get_or_load(cache_key, _render)

    def render_camera_png(
        self,
        sample_id: str,
        modality: str = "rgb",
        corruption_spec: Optional[Dict[str, Any]] = None,
        seed: int = 42,
        *,
        domain_pack: Optional[DomainPack] = None,
    ) -> bytes:
        pack = self.get_domain_pack(domain_pack)
        canon = pack.canonical_sensor_name(modality)
        if canon not in pack.report_visual_modalities and canon not in ("rgb", "thermal"):
            raise ReplayAccessError(f"Camera PNG preview supports image streams, got '{modality}'.")
        ctype, payload = self.render_preview(
            sample_id, canon, corruption_spec=corruption_spec, seed=seed, domain_pack=pack
        )
        if ctype != "image/png":
            raise ReplayAccessError(f"Stream '{modality}' did not render an image/png preview.")
        return payload

    def extract_point_cloud_bev(
        self,
        sample_id: str,
        modality: str = "lidar",
        max_points: int = 2048,
        corruption_spec: Optional[Dict[str, Any]] = None,
        seed: int = 42,
        *,
        domain_pack: Optional[DomainPack] = None,
    ) -> Dict[str, Any]:
        pack = self.get_domain_pack(domain_pack)
        canon = pack.canonical_sensor_name(modality)
        spec = pack.get_modality(canon) if canon in pack.sensor_order else None
        if spec is None or spec.handler_type != "point_cloud_4d":
            raise ReplayAccessError(f"BEV point extraction supports point_cloud_4d streams, got '{modality}'.")
        _, payload = self.render_preview(
            sample_id, canon, max_points=max_points, corruption_spec=corruption_spec, seed=seed, domain_pack=pack
        )
        return payload

    def extract_aux_telemetry(
        self,
        sample_id: str,
        corruption_spec: Optional[Dict[str, Any]] = None,
        seed: int = 42,
        *,
        domain_pack: Optional[DomainPack] = None,
    ) -> Dict[str, Any]:
        pack = self.get_domain_pack(domain_pack)
        _, payload = self.render_preview(
            sample_id, "aux", corruption_spec=corruption_spec, seed=seed, domain_pack=pack
        )
        return payload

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
