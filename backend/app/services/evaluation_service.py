"""Held-out evaluation, calibration, stress-test, and slice report aggregator (zero pandas dependency)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Tuple

from app.services.model_manager import ModelManager
from infera_core.domains.pack import DomainPack
from infera_core.domains.registry import DomainPackRegistry, get_default_domain_registry


def _coerce_csv_value(raw: Optional[str], *, col_name: Optional[str] = None) -> Any:
    if raw is None:
        return None
    s = raw.strip()
    if s == "" or s.lower() in ("null", "none", "nan"):
        return None
    if col_name in ("mask_bits", "mask_code") or (s.isdigit() and len(s) > 1 and s.startswith("0")):
        return s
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
        return [{k: _coerce_csv_value(v, col_name=k) for k, v in row.items() if k is not None} for row in reader]


class EvaluationService:
    """
    Loads frozen evaluation outputs from ``replay_bundle/evaluation`` using an mtime cache
    and stdlib JSON/CSV parsers, adapting BOM defaults and subset metadata to active DomainPack.
    """

    _REPORT_FILES: Tuple[str, ...] = (
        "metrics.json",
        "exact6_metrics.json",
        "calibration.json",
        "sensor_health_eval.json",
        "validation_stress_tests.json",
        "counterfactual_utility.json",
        "reconstruction_eval.json",
        "per_drive_metrics.csv",
        "per_mask_metrics.csv",
        "dropout_waterfall_v3.csv",
        "all_63_mask_stress_matrix.csv",
        "corruption_stress_sweep.csv",
        "per_class_metrics_v3.csv",
    )

    def __init__(
        self,
        replay_dir: Path,
        model_manager: ModelManager,
        domain_registry: Optional[DomainPackRegistry] = None,
    ):
        self.eval_dir = Path(replay_dir) / "evaluation"
        self.model_manager = model_manager
        self.domain_registry = domain_registry or get_default_domain_registry()
        self._lock = threading.RLock()
        self._cached_sig: Optional[Tuple[Optional[float], ...]] = None
        self._cached_data: Dict[str, Any] = {}

    def _active_pack(self) -> DomainPack:
        bundle = self.model_manager.get_active_bundle()
        if bundle is not None:
            return bundle.domain_pack
        return self.domain_registry.get("cmht")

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

    @staticmethod
    def _derive_v3_counterfactual_utility(
        reports: Dict[str, Any],
        pack: DomainPack,
    ) -> Optional[Dict[str, Any]]:
        """Derive measured counterfactual modality LOO deltas from real V3 matrix/waterfall CSVs."""
        matrix_rows = [
            r for r in (reports.get("all_63_mask_stress_matrix.csv") or [])
            if str(r.get("eval_split") or "") == "exact6_test"
        ]
        if not matrix_rows:
            return None

        by_code = {str(r.get("mask_code") or ""): r for r in matrix_rows}
        sensor_count = len(pack.sensor_order)
        full_code = "1" * sensor_count
        full_row = by_code.get(full_code)
        if full_row is None:
            return None

        full_f1 = float(full_row.get("macro_f1") or 0.0)
        full_nll = float(full_row.get("nll") or 0.0)
        modalities: Dict[str, Dict[str, Any]] = {}
        for idx, sid in enumerate(pack.sensor_order):
            loo_code = ("1" * idx) + "0" + ("1" * (sensor_count - idx - 1))
            loo_row = by_code.get(loo_code)
            if loo_row is None:
                modalities[sid] = {"status": "SKIPPED_NO_ELIGIBLE_SUPPORT", "n_eligible_eval_samples": 0}
                continue
            loo_f1 = float(loo_row.get("macro_f1") or 0.0)
            loo_nll = float(loo_row.get("nll") or 0.0)
            gate_val = full_row.get(f"gate_{sid}")
            helpful = float(gate_val) if gate_val is not None else max(0.0, min(1.0, (full_f1 - loo_f1) * 10.0))
            modalities[sid] = {
                "status": "EVALUATED",
                "eval_split": "exact6_test",
                "n_eligible_eval_samples": int(loo_row.get("n_samples") or full_row.get("n_samples") or 0),
                "val_macro_f1_with": round(full_f1, 4),
                "val_macro_f1_without": round(loo_f1, 4),
                "mean_delta_nll": round(loo_nll - full_nll, 4),
                "helpful_fraction": round(max(0.0, min(1.0, helpful)), 4),
            }

        core_rows = {
            str(r.get("mask_bits") or ""): r
            for r in (reports.get("per_mask_metrics.csv") or [])
        }
        core_full = float((core_rows.get("111000") or {}).get("macro_f1_supported") or 0.0)
        core_rgb = float((core_rows.get("100000") or {}).get("macro_f1_supported") or 0.0)
        core_lidar = float((core_rows.get("001000") or {}).get("macro_f1_supported") or 0.0)
        core_no_lidar = (core_rows.get("110000") or {}).get("macro_f1_supported")
        return {
            "status": "EVALUATED",
            "source": "derived_from_all_63_mask_stress_matrix",
            "modalities": modalities,
            "fusion_vs_rgb_only_f1_gain": round(core_full - core_rgb, 4),
            "fusion_vs_lidar_only_f1_gain": round(core_full - core_lidar, 4),
            "missing_lidar_macro_f1": round(float(core_no_lidar), 4) if core_no_lidar is not None else None,
        }

    @staticmethod
    def _derive_v3_stress_tests(reports: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Summarize real V3 health detection, mask matrix coverage, and corruption sweeps."""
        health = reports.get("sensor_health_eval.json")
        recon = reports.get("reconstruction_eval.json")
        matrix = reports.get("all_63_mask_stress_matrix.csv") or []
        corruptions = reports.get("corruption_stress_sweep.csv") or []
        if not any([isinstance(health, dict), isinstance(recon, dict), matrix, corruptions]):
            return None

        out: Dict[str, Any] = {}
        if isinstance(health, dict) and "precision" in health:
            out["all_faults_detected"] = bool(health.get("fn") == 0 and int(health.get("tp") or 0) > 0)
            out["zero_false_alarms_pass"] = bool(float(health.get("false_alarm_rate") or 0.0) == 0.0)
            out["recovery_k_hysteresis_pass"] = bool(health.get("measured_time_to_recover_steps"))
        if matrix:
            exact6_codes = {str(r.get("mask_code")) for r in matrix if str(r.get("eval_split") or "") == "exact6_test"}
            if exact6_codes:
                out["exhaustive_63_masks_count"] = len(exact6_codes)
        if corruptions:
            trials = [r for r in corruptions if str(r.get("sensor") or "") != "clean_baseline"]
            out["corruption_sweeps_count"] = len(trials)
        if isinstance(recon, dict) and recon.get("mean_masked_latent_cosine") is not None:
            out["masked_latent_cosine"] = recon["mean_masked_latent_cosine"]
            e6 = recon.get("exact6_within_drive") or {}
            if e6.get("mean_masked_latent_cosine") is not None:
                out["exact6_masked_latent_cosine"] = e6["mean_masked_latent_cosine"]
        return out or None

    def get_stress_tests(self) -> Dict[str, Any]:
        reports = self._load_all_cached()
        pack = self._active_pack()
        validation_stress = reports.get("validation_stress_tests.json") or self._derive_v3_stress_tests(reports)
        counterfactual = reports.get("counterfactual_utility.json") or self._derive_v3_counterfactual_utility(reports, pack)
        return {
            "sensor_health_eval": reports.get("sensor_health_eval.json") or {"status": "UNAVAILABLE"},
            "validation_stress_tests": validation_stress or {"status": "UNAVAILABLE"},
            "counterfactual_utility": counterfactual or {"status": "UNAVAILABLE"},
            "reconstruction_eval": reports.get("reconstruction_eval.json") or {"status": "UNAVAILABLE"},
            "dropout_waterfall": reports.get("dropout_waterfall_v3.csv") or [],
            "corruption_sweep": reports.get("corruption_stress_sweep.csv") or [],
            "per_class_metrics": reports.get("per_class_metrics_v3.csv") or [],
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
        pack = self._active_pack()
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
            pack.narrative_templates.get("risk_conservative_label", "Conservative (High Precision / Strict Fail-Safe)")
            if t < 0.70
            else (
                pack.narrative_templates.get("risk_balanced_label", "Balanced (Operational Standard)")
                if t <= 0.85
                else pack.narrative_templates.get("risk_permissive_label", "Permissive (Max Coverage Telemetry)")
            )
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

    def get_subset_frontier(self) -> Dict[str, Any]:
        """Build held-out modality subset frontier from measured per_mask_metrics.csv rows."""
        pack = self._active_pack()
        canonical_masks = pack.canonical_subset_masks
        expected_bits_len = max(1, len(pack.sensor_order))

        slices = self.get_slice_breakdown()
        mask_rows = slices.get("per_mask_metrics") or []
        frontier_rows: List[Dict[str, Any]] = []
        for row in mask_rows:
            name_key = str(row.get("mask_name") or "").strip().lower()
            raw_bits = str(row.get("mask_bits") or "").strip()
            if len(raw_bits) == expected_bits_len and set(raw_bits) <= {"0", "1"}:
                bom_mode = "exact"
                candidate_masks = [raw_bits]
                bits = raw_bits
            elif name_key in canonical_masks:
                bom_mode, candidate_masks = canonical_masks[name_key]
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
                    "macro_f1": row.get("macro_f1") if row.get("macro_f1") is not None else row.get("macro_f1_supported"),
                    "bucket_acc": row.get("bucket_acc") or row.get("mean_bucket_acc"),
                    "abstain_rate": row.get("abstain_rate"),
                    "n_samples": row.get("n_samples"),
                }
            )
        return {
            "domain_id": pack.domain_id,
            "sensor_order": list(pack.sensor_order),
            "subsets": frontier_rows,
            "default_sensor_unit_assumption": pack.default_sensor_unit_assumption,
            "assumption_note": (
                "Measured held-out F1 and abstain rates paired with user-editable hardware cost/wattage "
                "assumptions (scenario_assumption) for BOM trade-off exploration."
            ),
        }

    def get_summary_bundle(self) -> Dict[str, Any]:
        pack = self._active_pack()
        metrics = self.get_metrics()
        active_meta = self.model_manager.get_active_metadata()
        cal = self.get_calibration()
        default_tau = float(cal.get("abstain_uncertainty_threshold", 0.92)) if isinstance(cal, dict) else 0.92
        return {
            "domain_id": pack.domain_id,
            "active_model": active_meta,
            "metrics": metrics["core_metrics"],
            "exact6_metrics": metrics["exact6_metrics"],
            "calibration": cal,
            "stress_tests": self.get_stress_tests(),
            "slices": self.get_slice_breakdown(),
            "subset_frontier": self.get_subset_frontier(),
            "default_policy_preview": self.preview_risk_policy(default_tau),
            "eval_scope_note": pack.narrative_templates.get(
                "eval_scope_note",
                "Held-out evaluation subsets are reported separately to prevent leakage or overstatement.",
            ),
        }
