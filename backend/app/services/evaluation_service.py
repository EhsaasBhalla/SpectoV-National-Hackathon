"""Held-out evaluation, calibration, stress-test, and slice report aggregator (zero pandas dependency)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

from app.services.model_manager import ModelManager


def _coerce_csv_value(raw: Optional[str]) -> Any:
    if raw is None:
        return None
    s = raw.strip()
    if s == "" or s.lower() in ("null", "none", "nan"):
        return None
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    try:
        if "." not in s and "e" not in s.lower():
            return int(s)
        return float(s)
    except ValueError:
        return s


def _read_csv_records(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return [{k: _coerce_csv_value(v) for k, v in row.items() if k is not None} for row in reader]


class EvaluationService:
    """
    Loads frozen evaluation outputs from ``replay_bundle/evaluation`` using an mtime cache
    and stdlib JSON/CSV parsers, with graceful fallback to active bundle metadata.
    """

    _REPORT_FILES: Tuple[str, ...] = (
        "metrics.json",
        "exact6_metrics.json",
        "calibration.json",
        "sensor_health_eval.json",
        "validation_stress_tests.json",
        "counterfactual_utility.json",
        "per_drive_metrics.csv",
        "per_mask_metrics.csv",
    )

    def __init__(self, replay_dir: Path, model_manager: ModelManager):
        self.eval_dir = Path(replay_dir) / "evaluation"
        self.model_manager = model_manager
        self._lock = threading.RLock()
        self._cached_sig: Optional[Tuple[Optional[float], ...]] = None
        self._cached_data: Dict[str, Any] = {}

    def _signature(self) -> Tuple[Optional[float], ...]:
        sig = []
        for fname in self._REPORT_FILES:
            p = self.eval_dir / fname
            sig.append(p.stat().st_mtime if p.exists() else None)
        return tuple(sig)

    def _load_all_cached(self) -> Dict[str, Any]:
        with self._lock:
            sig = self._signature()
            if self._cached_sig == sig and self._cached_data:
                return self._cached_data

            parsed: Dict[str, Any] = {}
            for fname in self._REPORT_FILES:
                p = self.eval_dir / fname
                if not p.exists():
                    parsed[fname] = None
                    continue
                try:
                    if fname.endswith(".csv"):
                        parsed[fname] = _read_csv_records(p)
                    else:
                        parsed[fname] = json.loads(p.read_text(encoding="utf-8"))
                except Exception as exc:  # pragma: no cover - defensive corrupt report handling
                    parsed[fname] = {"status": "ERROR", "detail": str(exc)}

            self._cached_sig = sig
            self._cached_data = parsed
            return parsed

    def get_metrics(self) -> Dict[str, Any]:
        reports = self._load_all_cached()
        bundle = self.model_manager.get_active_bundle()
        core_metrics = reports.get("metrics.json")
        if core_metrics is None and bundle is not None:
            core_metrics = dict(bundle.metrics_summary)
        return {
            "core_metrics": core_metrics or {"status": "UNAVAILABLE"},
            "exact6_metrics": reports.get("exact6_metrics.json") or {"status": "UNAVAILABLE"},
        }

    def get_calibration(self) -> Dict[str, Any]:
        reports = self._load_all_cached()
        bundle = self.model_manager.get_active_bundle()
        cal = reports.get("calibration.json")
        if cal is None and bundle is not None:
            cal = dict(bundle.calibration)
        return cal or {"status": "UNAVAILABLE"}

    def get_stress_tests(self) -> Dict[str, Any]:
        reports = self._load_all_cached()
        return {
            "sensor_health_eval": reports.get("sensor_health_eval.json") or {"status": "UNAVAILABLE"},
            "validation_stress_tests": reports.get("validation_stress_tests.json") or {"status": "UNAVAILABLE"},
            "counterfactual_utility": reports.get("counterfactual_utility.json") or {"status": "UNAVAILABLE"},
        }

    def get_slice_breakdown(self) -> Dict[str, Any]:
        reports = self._load_all_cached()
        return {
            "per_drive_metrics": reports.get("per_drive_metrics.csv") or [],
            "per_mask_metrics": reports.get("per_mask_metrics.csv") or [],
        }

    def get_summary_bundle(self) -> Dict[str, Any]:
        metrics = self.get_metrics()
        active_meta = self.model_manager.get_active_metadata()
        return {
            "active_model": active_meta,
            "metrics": metrics["core_metrics"],
            "exact6_metrics": metrics["exact6_metrics"],
            "calibration": self.get_calibration(),
            "stress_tests": self.get_stress_tests(),
            "slices": self.get_slice_breakdown(),
            "eval_scope_note": (
                "CMHT count-bucket labels originate from LiDAR-annotated 3D detections; "
                "single-sensor baselines, missing-LiDAR slices, and within-drive exact-six subsets "
                "are reported separately to prevent leakage or overstatement."
            ),
        }
