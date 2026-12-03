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

    def preview_risk_policy(self, threshold: float) -> Dict[str, Any]:
        """
        Interpolate operating coverage, abstain rate, and selective accuracy cleanly across
        held-out risk-coverage threshold checkpoints without mutating active model calibration.
        """
        cal = self.get_calibration()
        curve = sorted(
            [dict(pt) for pt in (cal.get("risk_coverage_curve") or []) if isinstance(pt, dict)],
            key=lambda p: float(p.get("uncertainty_threshold", 0.0)),
        )
        t = max(0.05, min(0.99, float(threshold)))
        if not curve:
            return {
                "threshold": round(t, 3),
                "coverage": None,
                "abstain_rate": None,
                "selective_bucket_acc": None,
                "method": "unavailable",
                "note": "No held-out risk-coverage curve points available in bundle.",
            }

        if t <= float(curve[0].get("uncertainty_threshold", 0.0)):
            lo = hi = curve[0]
            alpha = 0.0
            mode = "clamped_lower_checkpoint"
        elif t >= float(curve[-1].get("uncertainty_threshold", 1.0)):
            lo = hi = curve[-1]
            alpha = 0.0
            mode = "clamped_upper_checkpoint"
        else:
            lo = hi = curve[0]
            alpha = 0.0
            mode = "linear_interpolation"
            for i in range(len(curve) - 1):
                t0 = float(curve[i].get("uncertainty_threshold", 0.0))
                t1 = float(curve[i + 1].get("uncertainty_threshold", 1.0))
                if t0 <= t <= t1:
                    lo, hi = curve[i], curve[i + 1]
                    alpha = (t - t0) / max(1e-6, t1 - t0)
                    break

        cov = (1.0 - alpha) * float(lo.get("coverage", 0.0)) + alpha * float(hi.get("coverage", 0.0))
        sacc = (1.0 - alpha) * float(lo.get("selective_bucket_acc", 0.0)) + alpha * float(
            hi.get("selective_bucket_acc", 0.0)
        )
        abstain_rate = max(0.0, min(1.0, 1.0 - cov))
        profile = (
            "Conservative (High Precision / Strict Fail-Safe)"
            if t < 0.70
            else ("Balanced (ADAS Standard)" if t <= 0.85 else "Permissive (Max Coverage Telemetry)")
        )
        return {
            "threshold": round(t, 3),
            "coverage": round(cov, 4),
            "abstain_rate": round(abstain_rate, 4),
            "selective_bucket_acc": round(sacc, 4),
            "risk_profile_label": profile,
            "method": mode,
            "note": "Interpolated strictly over saved held-out evaluation checkpoints; no online retraining.",
        }

    _CANONICAL_SUBSET_MASKS: Dict[str, Tuple[str, List[str]]] = {
        "exact_six": ("exact", ["111111"]),
        "all_core": ("exact", ["111000"]),
        "missing_lidar": ("exact", ["110000"]),
        "no_lidar": ("exact", ["110000"]),
        "missing_rgb": ("exact", ["011000"]),
        "no_rgb": ("exact", ["011000"]),
        "missing_thermal": ("exact", ["101000"]),
        "no_thermal": ("exact", ["101000"]),
        "only_rgb": ("exact", ["100000"]),
        "only_thermal": ("exact", ["010000"]),
        "only_lidar": ("exact", ["001000"]),
        "one_core_missing": ("range", ["011000", "101000", "110000"]),
        "two_core_missing": ("range", ["100000", "010000", "001000"]),
    }

    def get_subset_frontier(self) -> Dict[str, Any]:
        """Build held-out modality subset frontier from measured per_mask_metrics.csv rows."""
        slices = self.get_slice_breakdown()
        mask_rows = slices.get("per_mask_metrics") or []
        frontier_rows: List[Dict[str, Any]] = []
        for row in mask_rows:
            name_key = str(row.get("mask_name") or "").strip().lower()
            raw_bits = str(row.get("mask_bits") or "").strip()
            if len(raw_bits) == 6 and set(raw_bits) <= {"0", "1"}:
                bom_mode = "exact"
                candidate_masks = [raw_bits]
                bits = raw_bits
            elif name_key in self._CANONICAL_SUBSET_MASKS:
                bom_mode, candidate_masks = self._CANONICAL_SUBSET_MASKS[name_key]
                bits = candidate_masks[0] if bom_mode == "exact" else ""
            else:
                bom_mode = "unavailable"
                candidate_masks = []
                bits = ""

            active_count = bits.count("1") if bits else (candidate_masks[0].count("1") if candidate_masks else None)
            frontier_rows.append(
                {
                    "mask_name": row.get("mask_name"),
                    "mask_bits": bits,
                    "bom_mode": bom_mode,
                    "candidate_masks": candidate_masks,
                    "active_sensors_count": active_count,
                    "support_tier": row.get("support_tier"),
                    "macro_f1": row.get("macro_f1"),
                    "bucket_acc": row.get("bucket_acc") or row.get("mean_bucket_acc"),
                    "abstain_rate": row.get("abstain_rate"),
                    "n_samples": row.get("n_samples"),
                }
            )
        return {
            "subsets": frontier_rows,
            "default_sensor_unit_assumption": {
                "rgb": {"cost_usd": 120, "power_w": 3.5},
                "thermal": {"cost_usd": 650, "power_w": 4.0},
                "lidar": {"cost_usd": 2400, "power_w": 18.0},
                "radar_cmht": {"cost_usd": 380, "power_w": 5.5},
                "imu": {"cost_usd": 45, "power_w": 0.4},
                "gps": {"cost_usd": 90, "power_w": 0.8},
            },
            "assumption_note": (
                "Measured held-out F1 and abstain rates paired with user-editable hardware cost/wattage "
                "assumptions (scenario_assumption) for BOM trade-off exploration."
            ),
        }

    def get_summary_bundle(self) -> Dict[str, Any]:
        metrics = self.get_metrics()
        active_meta = self.model_manager.get_active_metadata()
        cal = self.get_calibration()
        default_tau = float(cal.get("abstain_uncertainty_threshold", 0.92)) if isinstance(cal, dict) else 0.92
        return {
            "active_model": active_meta,
            "metrics": metrics["core_metrics"],
            "exact6_metrics": metrics["exact6_metrics"],
            "calibration": cal,
            "stress_tests": self.get_stress_tests(),
            "slices": self.get_slice_breakdown(),
            "subset_frontier": self.get_subset_frontier(),
            "default_policy_preview": self.preview_risk_policy(default_tau),
            "eval_scope_note": (
                "CMHT count-bucket labels originate from LiDAR-annotated 3D detections; "
                "single-sensor baselines, missing-LiDAR slices, and within-drive exact-six subsets "
                "are reported separately to prevent leakage or overstatement."
            ),
        }
