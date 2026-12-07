"""Operational Sensor Intelligence & Epistemic Audit PDF Report generator powered by ReportLab."""

from __future__ import annotations

from datetime import datetime, timezone
import io
from typing import Any, Dict, List, Optional

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.db.repository import RunStore
from app.services.evaluation_service import EvaluationService
from app.services.explanation_service import build_recovery_situation_summary, build_situation_summary
from app.services.inference_service import InferenceService
from app.services.model_manager import ModelManager
from app.services.recovery_service import RecoveryService
from app.services.replay_service import ReplayService
from infera_core.constants import PROJECT_NAME
from infera_core.domains.pack import DomainPack
from infera_core.domains.registry import DomainPackRegistry, get_default_domain_registry


_C_NAVY = colors.HexColor("#0B1622")
_C_TEAL = colors.HexColor("#0F766E")
_C_BLUE = colors.HexColor("#1D4ED8")
_C_AMBER = colors.HexColor("#B45309")
_C_CORAL = colors.HexColor("#B91C1C")
_C_SLATE = colors.HexColor("#334155")
_C_MUTED = colors.HexColor("#64748B")
_C_BORDER = colors.HexColor("#CBD5E1")
_C_BG_SUBTLE = colors.HexColor("#F8FAFC")


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "—"
    try:
        return f"{round(float(val) * 100, 1)}%"
    except Exception:
        return "—"


def _fmt_num(val: Any, digits: int = 3) -> str:
    if val is None:
        return "—"
    try:
        return f"{float(val):.{digits}f}"
    except Exception:
        return "—"


def _build_live_gate_chart(
    sensor_status: Dict[str, Any],
    baseline_sensor_status: Optional[Dict[str, Any]] = None,
    pack: Optional[DomainPack] = None,
) -> Optional[Drawing]:
    """Render live operator-run modality gate allocation (and clean baseline delta if faulted)."""
    if not sensor_status:
        return None
    active_pack = pack or get_default_domain_registry().get("cmht")
    sensor_order = active_pack.sensor_order
    short_labels = active_pack.sensor_short_labels
    d = Drawing(475, 168)
    d.add(Rect(0, 0, 475, 168, fillColor=_C_BG_SUBTLE, strokeColor=_C_BORDER, strokeWidth=1, rx=6, ry=6))
    has_base = isinstance(baseline_sensor_status, dict) and len(baseline_sensor_status) > 0
    title = (
        "Live Session Sensor Gate Allocation (Clean Baseline vs. Tested Fault Condition)"
        if has_base
        else "Live Session Sensor Gate Allocation (α_m Across Surviving Modalities)"
    )
    d.add(String(12, 150, title, fontName="Helvetica-Bold", fontSize=8.2, fillColor=_C_NAVY))

    d.add(Rect(14, 134, 8, 8, fillColor=_C_TEAL, strokeColor=_C_TEAL))
    d.add(String(26, 135, "Active Gate Weight (α_m)", fontName="Helvetica", fontSize=6.8, fillColor=_C_SLATE))
    if has_base:
        d.add(Rect(150, 134, 8, 8, fillColor=_C_BLUE, strokeColor=_C_BLUE))
        d.add(String(162, 135, "Clean Baseline Gate (α_m)", fontName="Helvetica", fontSize=6.8, fillColor=_C_SLATE))

    labels = [short_labels.get(s, s) for s in sensor_order]
    cur_vals = [round(float((sensor_status.get(s) or {}).get("gate_weight") or 0.0), 3) for s in sensor_order]
    data = [cur_vals]
    if has_base:
        base_vals = [round(float((baseline_sensor_status.get(s) or {}).get("gate_weight") or 0.0), 3) for s in sensor_order]
        data.append(base_vals)

    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 26
    chart.height = 96
    chart.width = 415
    chart.data = data
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 6.8
    peak = max([max(row) for row in data] + [0.35])
    chart.valueAxis.valueMin = 0.0
    chart.valueAxis.valueMax = round(min(1.0, peak * 1.25), 2)
    chart.valueAxis.valueStep = round(max(0.1, chart.valueAxis.valueMax / 4.0), 2)
    chart.valueAxis.labels.fontSize = 6.8
    chart.bars[0].fillColor = _C_TEAL
    if has_base:
        chart.bars[1].fillColor = _C_BLUE
    chart.groupSpacing = 14
    chart.barSpacing = 2
    d.add(chart)
    return d


def _build_mask_chart_drawing(
    per_mask: List[Dict[str, Any]],
    tau_label: str = "0.92",
    pack: Optional[DomainPack] = None,
) -> Optional[Drawing]:
    """Operational degradation envelope showing reliability vs. required abstention rate across outage tiers."""
    if not per_mask:
        return None
    active_pack = pack or get_default_domain_registry().get("cmht")
    label_map = active_pack.mask_chart_labels
    d = Drawing(475, 168)
    d.add(Rect(0, 0, 475, 168, fillColor=_C_BG_SUBTLE, strokeColor=_C_BORDER, strokeWidth=1, rx=6, ry=6))
    d.add(
        String(
            12,
            150,
            f"Operational Reliability Envelope Across Sensor Outage Tiers (Policy τ = {tau_label})",
            fontName="Helvetica-Bold",
            fontSize=8.1,
            fillColor=_C_NAVY,
        )
    )
    d.add(Rect(14, 134, 8, 8, fillColor=_C_TEAL, strokeColor=_C_TEAL))
    d.add(String(26, 135, "Supported Accuracy / Macro-F1", fontName="Helvetica", fontSize=6.8, fillColor=_C_SLATE))
    d.add(Rect(168, 134, 8, 8, fillColor=_C_AMBER, strokeColor=_C_AMBER))
    d.add(String(180, 135, "Safety Abstain Rate", fontName="Helvetica", fontSize=6.8, fillColor=_C_SLATE))

    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 26
    chart.height = 96
    chart.width = 415
    labels = [label_map.get(str(r.get("mask_name", "")), str(r.get("mask_name", ""))[:15]) for r in per_mask[:6]]
    f1_vals = [round(float(r.get("macro_f1_supported") or r.get("macro_f1") or 0.0), 3) for r in per_mask[:6]]
    abs_vals = [round(float(r.get("abstain_rate") or 0.0), 3) for r in per_mask[:6]]
    chart.data = [f1_vals, abs_vals]
    chart.categoryAxis.categoryNames = labels
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 6.5
    chart.valueAxis.valueMin = 0.0
    chart.valueAxis.valueMax = 1.0
    chart.valueAxis.valueStep = 0.2
    chart.valueAxis.labels.fontSize = 6.8
    chart.bars[0].fillColor = _C_TEAL
    chart.bars[1].fillColor = _C_AMBER
    chart.groupSpacing = 12
    chart.barSpacing = 2
    d.add(chart)
    return d


def _build_recovery_trajectory_chart(
    sim_data: Dict[str, Any],
    pack: Optional[DomainPack] = None,
) -> Optional[Drawing]:
    """Render step-by-step faulty sensor quality (q_m) and fusion gate weight (α_m) ramp across a recovery clip."""
    steps = (sim_data or {}).get("steps") or []
    if not steps:
        return None
    active_pack = pack or get_default_domain_registry().get("cmht")
    sensor_label = active_pack.sensor_display_names.get(str(sim_data.get("faulty_sensor", "")), str(sim_data.get("faulty_sensor", "Sensor")))
    d = Drawing(475, 168)
    d.add(Rect(0, 0, 475, 168, fillColor=_C_BG_SUBTLE, strokeColor=_C_BORDER, strokeWidth=1, rx=6, ry=6))
    d.add(
        String(
            12,
            150,
            f"Recovery Trajectory · {sensor_label} ({sim_data.get('fault_mode', 'MISSING')} [{sim_data.get('outage_start')}, {sim_data.get('outage_end')}))",
            fontName="Helvetica-Bold",
            fontSize=8.0,
            fillColor=_C_NAVY,
        )
    )
    d.add(Rect(14, 134, 8, 8, fillColor=_C_TEAL, strokeColor=_C_TEAL))
    d.add(String(26, 135, "Sensor Quality q_m", fontName="Helvetica", fontSize=6.8, fillColor=_C_SLATE))
    d.add(Rect(126, 134, 8, 8, fillColor=_C_BLUE, strokeColor=_C_BLUE))
    d.add(String(138, 135, "Fusion Gate Weight α_m", fontName="Helvetica", fontSize=6.8, fillColor=_C_SLATE))

    shown = steps[:15]
    chart = VerticalBarChart()
    chart.x = 40
    chart.y = 26
    chart.height = 96
    chart.width = 415
    chart.data = [
        [round(float(s.get("faulty_sensor_quality") or 0.0), 3) for s in shown],
        [round(float(s.get("faulty_sensor_gate_weight") or 0.0), 3) for s in shown],
    ]
    chart.categoryAxis.categoryNames = [f"t={s.get('step_index', idx)}" for idx, s in enumerate(shown)]
    chart.categoryAxis.labels.fontName = "Helvetica"
    chart.categoryAxis.labels.fontSize = 6.5
    chart.valueAxis.valueMin = 0.0
    chart.valueAxis.valueMax = 1.0
    chart.valueAxis.valueStep = 0.2
    chart.valueAxis.labels.fontSize = 6.8
    chart.bars[0].fillColor = _C_TEAL
    chart.bars[1].fillColor = _C_BLUE
    chart.groupSpacing = 8
    chart.barSpacing = 1.5
    d.add(chart)
    return d


def _make_pdf_styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "h1": ParagraphStyle("InfH1", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=15.0, textColor=_C_NAVY, spaceAfter=4),
        "h2": ParagraphStyle("InfH2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.8, textColor=_C_TEAL, spaceBefore=9, spaceAfter=4),
        "body": ParagraphStyle("InfBody", parent=base["Normal"], fontName="Helvetica", fontSize=8.6, leading=13, textColor=_C_SLATE, spaceAfter=5),
        "small": ParagraphStyle("InfSmall", parent=base["Normal"], fontName="Helvetica", fontSize=7.5, leading=11, textColor=_C_MUTED, spaceAfter=4),
        "tbl": ParagraphStyle("InfTbl", parent=base["Normal"], fontName="Helvetica", fontSize=7.5, leading=10.5, textColor=_C_NAVY),
        "tbl_hdr": ParagraphStyle("InfTblHdr", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=7.6, leading=10.5, textColor=colors.white),
    }


def _styled_pdf_table(
    data: List[List[Any]],
    col_widths: List[float],
    styles: Dict[str, ParagraphStyle],
    header_bg=_C_NAVY,
) -> Table:
    wrapped = [
        [
            Paragraph(str(cell), styles["tbl_hdr"] if row_idx == 0 else styles["tbl"])
            if not isinstance(cell, (Paragraph, RLImage))
            else cell
            for cell in row
        ]
        for row_idx, row in enumerate(data)
    ]
    t = Table(wrapped, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), header_bg),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7.6),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, _C_BG_SUBTLE]),
                ("GRID", (0, 0), (-1, -1), 0.5, _C_BORDER),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return t


_CHROME_TITLES = {
    "incident": (
        "Operational Sensor Intelligence & Epistemic Audit Report",
        "INFERA · SENSOR INCIDENT & EPISTEMIC AUDIT REPORT",
        "Prepared for Perception Safety & Operations Lead",
    ),
    "policy": (
        "Dataset Contracts, Active Model Policy & Abstention Benchmark Report",
        "INFERA · DATASET CONTRACTS & POLICY AUDIT REPORT",
        "Model Policy (T, τ_abstain) & Held-Out Benchmark Record",
    ),
    "recovery": (
        "Sensor Recovery Hysteresis & Revalidation Audit Report",
        "INFERA · RECOVERY HYSTERESIS & REVALIDATION REPORT",
        "Sequential Outage Recovery & Pattern Agreement Record",
    ),
    "models": (
        "Model Registry, Artifact Checksums & Runtime Governance Report",
        "INFERA · MODEL REGISTRY & GOVERNANCE REPORT",
        "SHA-256 Artifact Provenance & Rollback Readiness",
    ),
}


class ProjectReportService:
    """Builds Operational Incident, Policy/Dataset Contract, Recovery Hysteresis, and Model Governance PDFs."""

    def __init__(
        self,
        model_manager: ModelManager,
        replay_service: ReplayService,
        evaluation_service: EvaluationService,
        inference_service: InferenceService,
        recovery_service: RecoveryService,
        run_store: RunStore,
        deploy_profile: str = "standard",
        db_mode: str = "sqlite",
        domain_registry: Optional[DomainPackRegistry] = None,
    ):
        self.model_manager = model_manager
        self.replay = replay_service
        self.evaluation = evaluation_service
        self.inference = inference_service
        self.recovery = recovery_service
        self.run_store = run_store
        self.deploy_profile = deploy_profile
        self.db_mode = db_mode
        self.domain_registry = domain_registry or get_default_domain_registry()

    def build_project_pdf(
        self,
        sample_id: Optional[str] = None,
        run_id: Optional[str] = None,
        sim_id: Optional[str] = None,
        policy_tau: Optional[float] = None,
        scope: str = "incident",
    ) -> bytes:
        clean_scope = scope if scope in _CHROME_TITLES else "incident"
        doc_title, chrome_left, chrome_right = _CHROME_TITLES[clean_scope]

        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=A4,
            leftMargin=16 * mm,
            rightMargin=16 * mm,
            topMargin=18 * mm,
            bottomMargin=16 * mm,
            title=f"{PROJECT_NAME.upper()} — {doc_title}",
            author="INFERA Perception Safety & Operations",
        )
        styles = _make_pdf_styles()

        def _draw_chrome(canvas, _doc):
            canvas.saveState()
            canvas.setStrokeColor(_C_BORDER)
            canvas.line(16 * mm, A4[1] - 13 * mm, A4[0] - 16 * mm, A4[1] - 13 * mm)
            canvas.setFont("Helvetica-Bold", 7.4)
            canvas.setFillColor(_C_TEAL)
            canvas.drawString(16 * mm, A4[1] - 11 * mm, chrome_left)
            canvas.setFont("Helvetica", 7.2)
            canvas.setFillColor(_C_MUTED)
            canvas.drawRightString(A4[0] - 16 * mm, A4[1] - 11 * mm, chrome_right)
            canvas.line(16 * mm, 12 * mm, A4[0] - 16 * mm, 12 * mm)
            canvas.drawString(16 * mm, 8.5 * mm, f"Issued {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · Operational Audit Record")
            canvas.drawRightString(A4[0] - 16 * mm, 8.5 * mm, f"Page {canvas.getPageNumber()}")
            canvas.restoreState()

        active_bundle = self.model_manager.get_active_bundle()
        pack = active_bundle.domain_pack if active_bundle is not None else self.replay.get_domain_pack()
        meta = self.model_manager.get_active_metadata() or {}
        cal_data = self.evaluation.get_calibration()
        slices_data = self.evaluation.get_slice_breakdown()
        effective_tau = policy_tau if policy_tau is not None else cal_data.get("abstain_uncertainty_threshold", 0.92)
        try:
            tau_val = max(0.1, min(0.99, float(effective_tau)))
        except Exception:
            tau_val = 0.92
        tau_str = f"{tau_val:.2f}"

        ctx = {
            "pack": pack,
            "bundle": active_bundle,
            "meta": meta,
            "cal_data": cal_data,
            "slices_data": slices_data,
            "tau_val": tau_val,
            "tau_str": tau_str,
            "styles": styles,
        }

        if clean_scope == "policy":
            story = self._build_policy_story(ctx)
        elif clean_scope == "recovery":
            story = self._build_recovery_story(ctx, sim_id=sim_id)
        elif clean_scope == "models":
            story = self._build_models_story(ctx)
        else:
            story = self._build_incident_story(ctx, sample_id=sample_id, run_id=run_id, sim_id=sim_id)

        doc.build(story, onFirstPage=_draw_chrome, onLaterPages=_draw_chrome)
        return buf.getvalue()

    def _build_policy_story(self, ctx: Dict[str, Any]) -> List[Any]:
        """Build standalone Dataset Contracts, Active Model Policy (T, τ), and Held-Out Benchmark PDF."""
        pack: DomainPack = ctx["pack"]
        bundle = ctx["bundle"]
        meta = ctx["meta"]
        cal_data = ctx["cal_data"]
        slices_data = ctx["slices_data"]
        tau_val = ctx["tau_val"]
        tau_str = ctx["tau_str"]
        styles = ctx["styles"]

        metrics_bundle = self.evaluation.get_metrics()
        core_m = metrics_bundle.get("core_metrics") or {}
        exact6_m = metrics_bundle.get("exact6_metrics") or {}
        stress = self.evaluation.get_stress_tests()
        frontier = self.evaluation.get_subset_frontier()
        policy_preview = self.evaluation.preview_risk_policy(tau_val)
        drives = self.replay.list_drives()
        contract = (bundle.model_contract if bundle is not None else {}) or {}
        thresh = (bundle.health_thresholds if bundle is not None else {}) or {}
        m_cfg = (bundle.model_config if bundle is not None else {}) or {}
        seq_label = pack.terminology.get("sequence_label", "Drive")
        display_names = pack.sensor_display_names

        story: List[Any] = []
        story.append(Paragraph("Dataset Contracts, Model Policy & Held-Out Evaluation Report", styles["h1"]))
        story.append(
            Paragraph(
                f"<b>Domain:</b> {pack.display_name} ({pack.domain_id}) &nbsp;|&nbsp; "
                f"<b>Active Model:</b> {meta.get('model_ref', 'standby')} ({meta.get('architecture', '—')}) &nbsp;|&nbsp; "
                f"<b>Runtime:</b> {self.deploy_profile} / {self.db_mode}",
                styles["small"],
            )
        )
        story.append(Spacer(1, 2 * mm))

        policy_rows = [
            ["Contract Version", str(contract.get("contract_version", pack.contract_version or "infera-inference-v1")),
             "Preprocess / Calib", f"{contract.get('preprocess_version', pack.preprocess_version or 'preprocess-v1')} · {contract.get('calibration_version', pack.calibration_version or 'calibration-v1')}"],
            ["Temperature Scaling (T)", _fmt_num(cal_data.get("temperature"), 4),
             "Abstention Threshold (τ)", f"{tau_str} ({policy_preview.get('risk_profile_label', 'Operational Standard')})"],
            ["Core-3 Held-Out F1", f"{_fmt_num(core_m.get('macro_f1_supported_classes'), 3)} (Bucket Acc {_fmt_pct(core_m.get('mean_bucket_acc'))}, n={core_m.get('n_samples', '—')})",
             "Calibrated ECE / NLL", f"ECE {_fmt_num(core_m.get('ece'), 3)} · NLL {_fmt_num(core_m.get('nll'), 3)} · Brier {_fmt_num(core_m.get('brier'), 3)}"],
            ["Within-Drive Exact-6 F1", str(_fmt_num(exact6_m.get("macro_f1_supported_classes"), 3) if exact6_m.get("macro_f1_supported_classes") is not None else exact6_m.get("status", "UNAVAILABLE")),
             "Est. Coverage / Abstain @ τ", f"Cov {_fmt_pct(policy_preview.get('coverage'))} · Abstain {_fmt_pct(policy_preview.get('abstain_rate'))} · Sel Acc {_fmt_pct(policy_preview.get('selective_bucket_acc'))}"],
        ]
        story.append(_styled_pdf_table(policy_rows, [110, 130, 112, 123], styles, header_bg=_C_TEAL))
        story.append(Spacer(1, 3 * mm))

        # Section 1: Dataset Contracts & Health Thresholds
        story.append(Paragraph("1. Dataset Contracts, Pre-Norm Health Bounds & Replay Splits", styles["h2"]))
        prov_note = contract.get("label_provenance") or pack.narrative_templates.get("eval_scope_note") or "Held-out splits reported separately to prevent leakage."
        story.append(Paragraph(f"<b>Provenance &amp; Split Isolation Notice:</b> {prov_note}", styles["body"]))
        contract_rows = [
            ["Contract Parameter", "Enforced Specification", "Target Classes &amp; Output Buckets", f"{', '.join(pack.class_names)} | {', '.join(pack.output_buckets)}"],
            ["Modalities Declared", ", ".join(display_names.get(s, s) for s in pack.sensor_order),
             "Tensor & Fusion Backbone", f"{m_cfg.get('image_size', '—')}×{m_cfg.get('image_size', '—')} · {m_cfg.get('rgb_backbone', '—')} + {m_cfg.get('thermal_backbone', '—')} ({m_cfg.get('fusion_mode', '—')})"],
            ["Pre-Norm MAD Limits", f"RGB MAD <= {thresh.get('max_rgb_hf_mad', '—')} · Thermal MAD <= {thresh.get('max_thermal_hf_mad', '—')}",
             "Recovery Hysteresis K / N", f"K = {thresh.get('recovery_valid_samples_K', 5)} valid samples · Degraded windows N = {thresh.get('degraded_enter_windows_N', 3)}"],
        ]
        story.append(_styled_pdf_table(contract_rows, [95, 145, 110, 125], styles))
        story.append(Spacer(1, 3 * mm))

        if drives:
            d_rows = [[f"{seq_label} ID", "Samples", "Splits", "Full-Sync %", "Recovery Clip", "Sensor Coverage"]]
            for drv in drives[:12]:
                cov_map = drv.get("sensor_coverage") or {}
                cov_txt = ", ".join(
                    f"{pack.sensor_short_labels.get(s, s)} {round(float(cov_map.get(s, 0.0)) * 100)}%"
                    for s in pack.sensor_order
                )
                d_rows.append([
                    str(drv.get("drive_id", "—")),
                    str(drv.get("sample_count", "—")),
                    ", ".join(drv.get("splits") or []),
                    _fmt_pct(drv.get("exact_six_fraction")),
                    "YES" if drv.get("has_recovery_clip") else "NO",
                    cov_txt,
                ])
            story.append(_styled_pdf_table(d_rows, [118, 42, 62, 52, 56, 145], styles))
            story.append(Spacer(1, 3 * mm))

        # Section 2: Temperature Calibration & Abstention Policy Envelope
        story.append(Paragraph("2. Temperature Scaling Calibration &amp; Selective Abstention Envelope", styles["h2"]))
        uncal = cal_data.get("uncalibrated_calib") or {}
        post_c = cal_data.get("calibrated_calib") or {}
        if uncal or post_c:
            cal_rows = [
                ["Calibration Metric", "Before Scaling", "After Scaling", "Operational Effect"],
                ["Expected Calibration Error (ECE)", _fmt_num(uncal.get("ece"), 3), _fmt_num(post_c.get("ece"), 3), "Aligns predicted confidence with empirical accuracy"],
                ["Negative Log-Likelihood (NLL)", _fmt_num(uncal.get("nll"), 3), _fmt_num(post_c.get("nll"), 3), "Improves proper probabilistic calibration"],
                ["Brier Score", _fmt_num(uncal.get("brier"), 3), _fmt_num(post_c.get("brier"), 3), f"Measured on validation split with T={_fmt_num(cal_data.get('temperature'), 3)}"],
            ]
            story.append(_styled_pdf_table(cal_rows, [120, 75, 75, 205], styles, header_bg=_C_BLUE))
            story.append(Spacer(1, 3 * mm))

        curve = cal_data.get("risk_coverage_curve") or []
        if curve:
            rc_rows = [["Threshold τ", "Est. Coverage", "Abstain Rate", "Selective Bucket Acc"]]
            for pt in curve[:8]:
                t_pt = float(pt.get("uncertainty_threshold", 0.0))
                cov_pt = float(pt.get("coverage", 0.0))
                rc_rows.append([
                    _fmt_num(t_pt, 2),
                    _fmt_pct(cov_pt),
                    _fmt_pct(1.0 - cov_pt),
                    _fmt_pct(pt.get("selective_bucket_acc")),
                ])
            story.append(_styled_pdf_table(rc_rows, [115, 120, 120, 120], styles))
            story.append(Spacer(1, 3 * mm))

        per_mask = slices_data.get("per_mask_metrics") or []
        mask_chart = _build_mask_chart_drawing(per_mask, tau_label=tau_str, pack=pack)
        if mask_chart is not None:
            story.append(mask_chart)

        # Page 2: Support Groups, Validation Benchmarks, Slices & Sign-Off
        story.append(PageBreak())
        story.append(Paragraph("3. Held-Out Availability Support Groups, Stress Checks &amp; Mask Slices", styles["h2"]))
        groups = cal_data.get("group_metrics") or {}
        if groups:
            g_rows = [["Availability Support Group", "Samples (n)", "Macro-F1", "Calibrated ECE", "Note"]]
            for gname, ginfo in groups.items():
                g_rows.append([
                    str(gname),
                    str(ginfo.get("n_samples", ginfo.get("n", "—"))),
                    _fmt_num(ginfo.get("macro_f1", ginfo.get("macro_f1_supported")), 3),
                    _fmt_num(ginfo.get("ece"), 3),
                    "Zero-leakage held-out evaluation group",
                ])
            story.append(_styled_pdf_table(g_rows, [135, 65, 65, 75, 135], styles))
            story.append(Spacer(1, 3 * mm))

        h_eval = stress.get("sensor_health_eval") or {}
        st_checks = stress.get("validation_stress_tests") or {}
        if h_eval or st_checks:
            st_rows = [["Benchmark / Automated Invariant", "Measured Outcome"]]
            if h_eval.get("precision") is not None:
                st_rows.append(["Sensor Fault Detection (Precision / Recall / FAR)", f"{_fmt_pct(h_eval.get('precision'))} / {_fmt_pct(h_eval.get('recall'))} / {_fmt_pct(h_eval.get('false_alarm_rate'))}"])
            for sk, sv in list(st_checks.items())[:8]:
                val_txt = "PASS" if sv is True else ("FAIL" if sv is False else (_fmt_num(sv, 3) if isinstance(sv, float) else str(sv)))
                st_rows.append([str(sk).replace("_", " ").title(), val_txt])
            story.append(_styled_pdf_table(st_rows, [235, 240], styles, header_bg=_C_TEAL))
            story.append(Spacer(1, 3 * mm))

        if per_mask:
            unit_costs = frontier.get("default_sensor_unit_assumption") or {}
            m_rows = [["Held-Out Subset Mask", "Tier / Bits", "Samples", "Macro-F1", "Abstain Rate", "Est. Unit BOM"]]
            for r in per_mask[:12]:
                bits = str(r.get("mask_bits") or "")
                if len(bits) == len(pack.sensor_order) and set(bits) <= {"0", "1"}:
                    bom_usd = sum(float((unit_costs.get(s) or {}).get("cost_usd", 0)) for s, b in zip(pack.sensor_order, bits) if b == "1")
                    bom_txt = f"${round(bom_usd):,}"
                else:
                    bom_txt = "—"
                m_rows.append([
                    str(r.get("mask_name", "—")),
                    f"{r.get('support_tier', '—')} ({bits or '—'})",
                    str(r.get("n_samples", "—")),
                    _fmt_num(r.get("macro_f1") if r.get("macro_f1") is not None else r.get("macro_f1_supported"), 3),
                    _fmt_pct(r.get("abstain_rate")),
                    bom_txt,
                ])
            story.append(_styled_pdf_table(m_rows, [110, 115, 55, 65, 65, 65], styles))
            story.append(Spacer(1, 4 * mm))

        story.append(Paragraph("4. Abstention Policy &amp; Dataset Contract Sign-Off Rules", styles["h2"]))
        rules = [
            ["Governance Check", "Enforced Value / Split", "Deployment Requirement"],
            ["Abstention Operating Point", f"τ_abstain = {tau_str}", "Reject/ABSTAIN estimates exceeding calibrated normalized entropy τ without retraining weights."],
            ["Pre-Norm Fault Guard", f"RGB <= {thresh.get('max_rgb_hf_mad', '—')}, Thermal <= {thresh.get('max_thermal_hf_mad', '—')}", "Force dead, corrupted, or >50ms UNSYNCED streams to α_m = 0.000 before cross-modal attention."],
            ["Dataset Leakage Isolation", "LODO Splits · Core-3 vs Exact-6", "Keep night-rain Core-3 and within-drive Exact-6 benchmarks isolated; never pool across train/test drives."],
        ]
        story.append(_styled_pdf_table(rules, [115, 130, 230], styles, header_bg=_C_TEAL))
        return story

    def _build_recovery_story(self, ctx: Dict[str, Any], *, sim_id: Optional[str] = None) -> List[Any]:
        """Build Recovery Timeline PDF focused strictly on the selected or most recent hysteresis simulation."""
        pack: DomainPack = ctx["pack"]
        meta = ctx["meta"]
        cal_data = ctx["cal_data"]
        styles = ctx["styles"]
        display_names = pack.sensor_display_names

        sim_data = None
        if sim_id:
            try:
                sim_data = self.recovery.get_simulation(sim_id)
            except Exception:
                sim_data = None
        if sim_data is None and hasattr(self.recovery, "get_latest_simulation"):
            try:
                sim_data = self.recovery.get_latest_simulation()
            except Exception:
                sim_data = None

        story: List[Any] = []
        story.append(Paragraph("Sensor Recovery Hysteresis & Revalidation Audit Report", styles["h1"]))
        story.append(
            Paragraph(
                f"<b>Domain:</b> {pack.display_name} &nbsp;|&nbsp; "
                f"<b>Active Model:</b> {meta.get('model_ref', 'standby')} (T={_fmt_num(cal_data.get('temperature'), 3)})",
                styles["small"],
            )
        )
        story.append(Spacer(1, 2 * mm))

        if sim_data is None:
            story.append(Paragraph("1. Recovery Simulation Status", styles["h2"]))
            story.append(
                Paragraph(
                    "No Recovery Clip simulation has been executed yet in this environment. Select a fault scenario on "
                    "<i>Recovery Timeline</i> (such as <b>Tunnel RGB Blackout [1,3)</b> or <b>LiDAR Rain Degraded [2,4)</b>) "
                    "or trigger <b>Probe Recovery Clip</b> on Live Console to populate hysteresis recovery metrics.",
                    styles["body"],
                )
            )
            return story

        rs = sim_data.get("revalidation_summary") or {}
        sim_sit = sim_data.get("situation_summary") or build_recovery_situation_summary(sim_data, domain_pack=pack)
        faulty_label = display_names.get(str(sim_data.get("faulty_sensor", "")), str(sim_data.get("faulty_sensor", "Sensor")))

        summary_rows = [
            ["Simulation ID", str(sim_data.get("sim_id", "—")), "Clip Drive", str(sim_data.get("clip_drive_id", "—"))],
            ["Faulty Sensor / Mode", f"{faulty_label} ({sim_data.get('fault_mode', 'MISSING')})",
             "Outage Window", f"Frames [{sim_data.get('outage_start')}, {sim_data.get('outage_end')}) · {sim_data.get('n_steps', '—')} total"],
            ["Hysteresis Contract (K)", f"K = {sim_data.get('recovery_valid_samples_K', 5)} · Recovered Steps: {sim_data.get('recovered_steps', 'N/A')}",
             "Revalidation Status", "REVALIDATED" if rs.get("revalidated") else "OBSERVING"],
            ["Spatial Pattern Agreement", _fmt_pct(rs.get("mean_agreement")),
             "Reconstruction MAE / Gain", f"MAE {_fmt_num(rs.get('mean_mae'), 3)} · Gain {_fmt_num(rs.get('final_recalibration_gain'), 2)}x · {sim_data.get('total_latency_ms', '—')} ms"],
        ]
        story.append(_styled_pdf_table(summary_rows, [95, 145, 95, 140], styles, header_bg=_C_TEAL))
        story.append(Spacer(1, 3 * mm))

        story.append(Paragraph("1. Situational Assessment &amp; Hysteresis Narrative", styles["h2"]))
        if sim_sit.get("summary"):
            story.append(Paragraph(f"<b>Assessment:</b> {sim_sit.get('summary')}", styles["body"]))
        if sim_sit.get("recovery_revalidation_narrative"):
            story.append(Paragraph(str(sim_sit["recovery_revalidation_narrative"]), styles["body"]))

        story.append(Paragraph("2. Sensor Quality (q_m) &amp; Gate Weight (α_m) Recovery Ramp", styles["h2"]))
        traj_chart = _build_recovery_trajectory_chart(sim_data, pack=pack)
        if traj_chart is not None:
            story.append(traj_chart)
            story.append(Spacer(1, 3 * mm))

        steps = sim_data.get("steps") or []
        if steps:
            story.append(Paragraph("3. Frame-by-Frame Recovery State &amp; Epistemic Ledger", styles["h2"]))
            step_rows = [["Step", "Frame Sample", "Fault State", "Quality q_m", "Gate α_m", "Entropy H", "Verdict", "Info State"]]
            for st in steps:
                step_rows.append([
                    f"t={st.get('step_index', '—')}",
                    str(st.get("sample_id", "—"))[-12:],
                    str(st.get("faulty_sensor_state", "—")),
                    _fmt_num(st.get("faulty_sensor_quality"), 3),
                    _fmt_num(st.get("faulty_sensor_gate_weight"), 3),
                    _fmt_num(st.get("uncertainty_score"), 3),
                    str(st.get("decision", "—")),
                    str(st.get("information_state", "—")),
                ])
            story.append(_styled_pdf_table(step_rows, [32, 82, 70, 54, 54, 54, 58, 71], styles))
            story.append(Spacer(1, 3 * mm))

        reval_steps = [st for st in steps if isinstance(st.get("revalidation"), dict)]
        if reval_steps:
            rv_rows = [["Step", "Spatial Agreement", "Reconstruction MAE", "Latent Cosine", "Recalibration Gain", "Presence Delta"]]
            for st in reval_steps:
                rv = st["revalidation"]
                rv_rows.append([
                    f"t={st.get('step_index', '—')}",
                    _fmt_pct(rv.get("pattern_agreement")),
                    _fmt_num(rv.get("reconstruction_mae"), 3),
                    _fmt_num(rv.get("latent_cosine"), 3),
                    f"{_fmt_num(rv.get('applied_recalibration_gain'), 2)}x",
                    _fmt_num(rv.get("presence_delta"), 3),
                ])
            story.append(_styled_pdf_table(rv_rows, [45, 86, 86, 86, 92, 80], styles, header_bg=_C_BLUE))
        return story

    def _build_models_story(self, ctx: Dict[str, Any]) -> List[Any]:
        """Build Model Registry, Artifact SHA-256 Digest & Runtime Governance PDF."""
        meta = ctx["meta"]
        cal_data = ctx["cal_data"]
        tau_str = ctx["tau_str"]
        styles = ctx["styles"]
        catalog = self.model_manager.list_models()
        audit_log = self.model_manager.get_audit_log() or []

        story: List[Any] = []
        story.append(Paragraph("Model Registry, SHA-256 Integrity &amp; Runtime Governance Report", styles["h1"]))
        story.append(
            Paragraph(
                f"<b>Deploy Profile:</b> {catalog.get('deploy_profile', self.deploy_profile)} &nbsp;|&nbsp; "
                f"<b>Rollback Strategy:</b> {catalog.get('rollback_mode', 'in_memory')} &nbsp;|&nbsp; "
                f"<b>Calibration T:</b> {_fmt_num(cal_data.get('temperature'), 3)} (τ={tau_str})",
                styles["small"],
            )
        )
        story.append(Spacer(1, 2 * mm))

        active_rows = [
            ["Active Reference", str(meta.get("model_ref", "standby")), "Version / Aliases", f"{meta.get('version', '—')} ({', '.join(meta.get('aliases') or []) or 'local'})"],
            ["Architecture", str(meta.get("architecture", "—")), "Artifact Source", str(catalog.get("model_source", meta.get("model_source", "—")))],
            ["SHA-256 Digest", str(meta.get("digest", "—")), "Rollback Available", "YES" if catalog.get("can_rollback") else "No prior slot stacked"],
            ["Domain / Modalities", f"{meta.get('domain_id', 'cmht')} · {', '.join(meta.get('supported_modalities') or [])}", "Runtime Note", str(meta.get("runtime_note") or "Standard low-memory CPU/GPU execution profile")],
        ]
        story.append(_styled_pdf_table(active_rows, [92, 148, 92, 143], styles, header_bg=_C_TEAL))
        story.append(Spacer(1, 3 * mm))

        models = catalog.get("models") or []
        story.append(Paragraph("1. Approved Model Artifact Catalog", styles["h2"]))
        if models:
            m_rows = [["Artifact Name", "Version / Ref", "Aliases", "Status", "Digest / Notes"]]
            for m in models:
                m_rows.append([
                    str(m.get("artifact_name", "—")),
                    str(m.get("version") or m.get("reference") or "—"),
                    ", ".join(m.get("aliases") or []) or "—",
                    "ACTIVE" if m.get("active") else "STANDBY",
                    str(m.get("digest") or "Verified Registry Entry")[:36],
                ])
            story.append(_styled_pdf_table(m_rows, [95, 110, 75, 58, 137], styles))
        else:
            story.append(Paragraph("No additional model artifacts enumerated beyond active bundle.", styles["body"]))
        story.append(Spacer(1, 3 * mm))

        story.append(Paragraph("2. Model Switching &amp; Security Audit Trail", styles["h2"]))
        if audit_log:
            a_rows = [["Timestamp (UTC)", "Action", "Actor", "Reference", "Status", "Detail"]]
            for ev in reversed(audit_log[-12:]):
                a_rows.append([
                    str(ev.get("timestamp_utc", "—"))[:19],
                    str(ev.get("action", "—")),
                    str(ev.get("actor", "—")),
                    str(ev.get("reference", "—"))[:28],
                    str(ev.get("status", "—")),
                    str(ev.get("detail", "—"))[:44],
                ])
            story.append(_styled_pdf_table(a_rows, [86, 66, 56, 98, 52, 117], styles, header_bg=_C_BLUE))
        else:
            story.append(Paragraph("No runtime model switches recorded since startup.", styles["body"]))
        return story

    def _build_incident_story(
        self,
        ctx: Dict[str, Any],
        *,
        sample_id: Optional[str] = None,
        run_id: Optional[str] = None,
        sim_id: Optional[str] = None,
    ) -> List[Any]:
        """Build operational Sensor Incident & Epistemic Audit PDF grounded in active live frame/run state."""
        pack: DomainPack = ctx["pack"]
        meta = ctx["meta"]
        cal_data = ctx["cal_data"]
        slices_data = ctx["slices_data"]
        tau_str = ctx["tau_str"]
        styles = ctx["styles"]

        display_names = pack.sensor_display_names
        sensor_order = pack.sensor_order
        n_sensors = len(sensor_order)
        seq_label = pack.terminology.get("sequence_label", "Drive")
        frame_label = pack.terminology.get("sample_label", "Frame")

        try:
            recent_runs = self.run_store.list_runs(limit=8)
        except Exception:
            recent_runs = []
        try:
            selected_run = (
                self.inference.get_run(run_id)
                if run_id
                else (self.inference.get_run(recent_runs[0]["run_id"]) if recent_runs else None)
            )
        except Exception:
            selected_run = None
        try:
            sim_data = self.recovery.get_simulation(sim_id) if sim_id else None
        except Exception:
            sim_data = None

        target_sid = sample_id or (selected_run.get("sample_id") if selected_run else None)
        sample_detail: Optional[Dict[str, Any]] = None
        if not target_sid:
            listed = self.replay.list_samples(limit=1)
            if listed["samples"]:
                target_sid = listed["samples"][0]["sample_id"]
        if target_sid:
            try:
                sample_detail = self.replay.get_sample_entry(target_sid)
            except Exception:
                sample_detail = None

        if selected_run is None and target_sid and ctx["bundle"] is not None:
            try:
                selected_run = self.inference.run_inference(target_sid, persist=False)
            except Exception:
                selected_run = None

        active_drive = (
            (selected_run or {}).get("drive_id")
            or (sample_detail or {}).get("drive_id")
            or (sim_data or {}).get("clip_drive_id")
            or "—"
        )
        sit = (selected_run or {}).get("situation_summary") or {}
        if not sit and selected_run is not None:
            sit = build_situation_summary(
                decision=selected_run.get("decision", "ESTIMATE"),
                abstain_reason=selected_run.get("abstain_reason"),
                support_tier=selected_run.get("support_tier", "full_core"),
                uncertainty_score=float(selected_run.get("uncertainty_score", 0.0)),
                sensor_status=selected_run.get("sensor_status") or {},
                scene_state=selected_run.get("scene_state") or {},
                reconstruction=selected_run.get("reconstruction"),
                revalidation=selected_run.get("revalidation"),
                uncertainty_decomposition=selected_run.get("uncertainty_decomposition"),
                timestamp=float(selected_run.get("timestamp", 0.0)),
                domain_pack=pack,
                domain_id=selected_run.get("domain_id"),
            )

        decision = str((selected_run or {}).get("decision", "N/A"))
        info_state = str(sit.get("overall_information_state") or "OBSERVED")
        uncert = (selected_run or {}).get("uncertainty_score")
        conf_pct = sit.get("confidence_pct")
        if conf_pct is None and uncert is not None:
            conf_pct = max(0, min(100, round((1.0 - float(uncert)) * 100)))

        story: List[Any] = []
        story.append(Paragraph("Operational Sensor Intelligence &amp; Epistemic Audit Report", styles["h1"]))
        story.append(
            Paragraph(
                "<b>Target Role:</b> Perception Safety Engineer &amp; Fleet Operations Lead &nbsp;|&nbsp; "
                f"<b>Model Policy:</b> {meta.get('model_ref', 'standby')} (T={cal_data.get('temperature', 1.0)}, τ_abstain={tau_str})",
                styles["small"],
            )
        )
        story.append(Spacer(1, 2 * mm))

        ctx_rows = [
            [f"Audited {seq_label}", str(active_drive), f"Audited {frame_label}", str(target_sid or "—")],
            ["Run Record", str((selected_run or {}).get("run_id") or "Live preview"), "Recovery Sim", str((sim_data or {}).get("sim_id") or "Not triggered in session")],
            ["Operational Verdict", f"{decision} ({(selected_run or {}).get('support_tier', '—')})", "Information State", info_state],
            ["Calibrated Certainty", f"{conf_pct if conf_pct is not None else '—'}% (H={_fmt_num(uncert, 3)})", "Runtime Latency", f"{_fmt_num((selected_run or {}).get('latency_ms'), 2)} ms"],
        ]
        story.append(_styled_pdf_table(ctx_rows, [85, 152, 85, 153], styles, header_bg=_C_TEAL))
        story.append(Spacer(1, 4 * mm))

        story.append(Paragraph("1. Situational Assessment &amp; Operational Decision Brief", styles["h2"]))
        if sit:
            story.append(Paragraph(f"<b>Assessment:</b> {sit.get('headline', '—')}", styles["body"]))
            story.append(Paragraph(str(sit.get("environmental_situation", "")), styles["body"]))
            story.append(Paragraph(f"<b>Sensor Posture:</b> {sit.get('sensor_availability_narrative', '—')}", styles["body"]))
            story.append(Paragraph(f"<b>Lost Direct Evidence:</b> {sit.get('lost_information', '—')}", styles["body"]))
            story.append(Paragraph(f"<b>Confidence &amp; Uncertainty:</b> {sit.get('confidence_and_uncertainty_narrative', '—')}", styles["body"]))
        else:
            story.append(Paragraph("Run a frame inspection or failure stress test to populate situational AI findings.", styles["body"]))

        story.append(Paragraph(f"2. Captured Sensor Views &amp; {n_sensors}-Modality Telemetry Health", styles["h2"]))
        visual_mods = list(pack.report_visual_modalities)[:2]
        if target_sid and visual_mods:
            try:
                corr = (selected_run or {}).get("corruption_preset") or {}
                s_stat = (selected_run or {}).get("sensor_status") or {}
                hdr_cells = []
                img_cells = []
                for vm in visual_mods:
                    png_bytes = self.replay.render_camera_png(target_sid, vm, domain_pack=pack)
                    v_note = (
                        "FAULTED / OFFLINE"
                        if (s_stat.get(vm) and not s_stat[vm].get("available"))
                        else ("CORRUPTED" if vm in corr else "DIRECT CAPTURE")
                    )
                    hdr_cells.append(Paragraph(f"<b>{display_names.get(vm, vm)} ({target_sid} — {v_note})</b>", styles["small"]))
                    img_cells.append(RLImage(io.BytesIO(png_bytes), width=140, height=106))
                col_w = [235, 235] if len(visual_mods) == 2 else [470]
                img_tbl = Table([hdr_cells, img_cells], colWidths=col_w)
                img_tbl.setStyle(
                    TableStyle(
                        [
                            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                            ("BOX", (0, 0), (-1, -1), 0.5, _C_BORDER),
                            ("BACKGROUND", (0, 0), (-1, -1), _C_BG_SUBTLE),
                            ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.append(img_tbl)
                story.append(Spacer(1, 3 * mm))
            except Exception:
                pass

        if selected_run is not None:
            s_stat = selected_run.get("sensor_status") or {}
            base_stat = (selected_run.get("baseline") or {}).get("sensor_status") or {}
            s_rows = [["Sensor Modality", "Health State", "Information State", "Quality q_m", "Fusion Weight α_m", "Fault / Reason"]]
            for s in sensor_order:
                entry = s_stat.get(s, {})
                reason = entry.get("reason") or ("Clean synchronized input" if entry.get("available") else "Disconnected")
                s_rows.append([
                    display_names.get(s, s),
                    str(entry.get("state", "—")),
                    str(entry.get("information_state") or entry.get("telemetry_status") or "—"),
                    _fmt_num(entry.get("quality"), 3),
                    _fmt_num(entry.get("gate_weight"), 3),
                    str(reason)[:44],
                ])
            story.append(_styled_pdf_table(s_rows, [86, 66, 74, 52, 62, 135], styles))
            story.append(Spacer(1, 4 * mm))
            gate_chart = _build_live_gate_chart(s_stat, base_stat if base_stat else None, pack=pack)
            if gate_chart is not None:
                story.append(gate_chart)
                story.append(Spacer(1, 3 * mm))

        story.append(Paragraph("3. Missing-Sensor Reconstruction, Counterfactual Impact &amp; Safety Boundaries", styles["h2"]))
        recon_data = (selected_run or {}).get("reconstruction") or {}
        recon_mods = recon_data.get("reconstructed_modalities") or {}
        if recon_data.get("has_reconstruction") and recon_mods:
            rec_rows = [["Impaired Sensor", "State", "Surviving Contributors + History", "Reconstructed Spatial/Range Summary", "Confidence"]]
            for mod_id, rec in recon_mods.items():
                cw = rec.get("contributor_weights") or {}
                contributors = ", ".join(
                    f"{display_names.get(str(src), str(src))}: {round(float(w) * 100)}%"
                    for src, w in sorted(cw.items(), key=lambda kv: -float(kv[1]))[:4]
                )
                hist_ctx = rec.get("historical_context") or {}
                if hist_ctx.get("used") and float(hist_ctx.get("weight") or 0.0) > 0.0:
                    contributors += (
                        f" + History t-{hist_ctx.get('frames_ago', 1)}"
                        f" ({round(float(hist_ctx.get('weight', 0.0)) * 100)}%)"
                    )
                rep = rec.get("reconstructed_representation") or {}
                q2x2 = rep.get("spatial_map_2x2")
                if isinstance(q2x2, list) and len(q2x2) >= 4:
                    q_txt = f"2×2 NW:{round(float(q2x2[0])*100)}% NE:{round(float(q2x2[1])*100)}% SW:{round(float(q2x2[2])*100)}% SE:{round(float(q2x2[3])*100)}%"
                else:
                    q_txt = "No spatial proxy"
                rng3 = rep.get("range_profile_3")
                if isinstance(rng3, list) and len(rng3) >= 3:
                    r_txt = f"Near:{round(float(rng3[0])*100)}% Mid:{round(float(rng3[1])*100)}% Far:{round(float(rng3[2])*100)}%"
                else:
                    r_txt = "No range proxy"
                spatial_txt = f"{q_txt} | {r_txt}" if rep else "Halted (UNCERTAIN)"
                rec_rows.append([
                    display_names.get(mod_id, mod_id),
                    str(rec.get("information_state", "INFERRED")),
                    contributors or "Insufficient cross-modal evidence",
                    spatial_txt,
                    _fmt_pct(rec.get("reconstruction_confidence")),
                ])
            story.append(_styled_pdf_table(rec_rows, [72, 62, 136, 150, 55], styles, header_bg=_C_BLUE))
            story.append(Spacer(1, 3 * mm))

            limits_bullets = [
                f"• <b>{display_names.get(m, m)}:</b> {r.get('limitations', 'Estimated proxy — verify optically/physically when restored.')}"
                for m, r in recon_mods.items()
            ]
            story.append(Paragraph("<b>Critical Non-Observed Boundaries (Do Not Treat as Direct Measurement):</b><br/>" + "<br/>".join(limits_bullets), styles["body"]))
        else:
            story.append(
                Paragraph(
                    f"All active modalities in run {(selected_run or {}).get('run_id', 'preview')} met direct signal health criteria — "
                    "no temporary cross-modal reconstruction proxy was required. (Trigger a camera/LiDAR fault scenario to audit fallback reconstruction behavior.)",
                    styles["body"],
                )
            )

        baseline_snap = (selected_run or {}).get("baseline")
        if isinstance(baseline_snap, dict):
            story.append(Paragraph("Fault Stress Impact (Clean Baseline vs. Tested Outage Condition)", styles["h2"]))
            b_unc = float(baseline_snap.get("uncertainty_score", 0.0))
            m_unc = float((selected_run or {}).get("uncertainty_score", 0.0))
            delta_h = m_unc - b_unc
            cf_rows = [
                ["Audit Dimension", "Clean Baseline", "Under Tested Fault", "Operational Delta"],
                ["Decision Verdict", str(baseline_snap.get("decision", "—")), decision, "SAFE ABSTAIN TRIGGERED" if decision == "ABSTAIN" and baseline_snap.get("decision") == "ESTIMATE" else "Continuity Preserved"],
                ["Support Tier", str(baseline_snap.get("support_tier", "—")), str((selected_run or {}).get("support_tier", "—")), "Reweighted surviving streams"],
                ["Normalized Entropy H", _fmt_num(b_unc, 4), _fmt_num(m_unc, 4), f"{'+' if delta_h >= 0 else ''}{delta_h:.4f}"],
            ]
            story.append(_styled_pdf_table(cf_rows, [110, 115, 115, 135], styles))
            story.append(Spacer(1, 3 * mm))

        story.append(Paragraph("4. Sensor Recovery Hysteresis &amp; Revalidation Audit", styles["h2"]))
        reval_single = ((selected_run or {}).get("revalidation") or {}).get("sensors") or {}
        if sim_data is not None:
            rs = sim_data.get("revalidation_summary") or {}
            sim_sit = sim_data.get("situation_summary") or build_recovery_situation_summary(sim_data)
            story.append(
                Paragraph(
                    f"<b>Clip Verification ({sim_data.get('sim_id')} · {sim_data.get('clip_drive_id')}):</b> "
                    f"Audited {display_names.get(sim_data.get('faulty_sensor', ''), 'sensor')} "
                    f"({sim_data.get('fault_mode')}) outage across steps [{sim_data.get('outage_start')}, {sim_data.get('outage_end')}). "
                    f"Stabilized in <b>{sim_data.get('recovered_steps', 'N/A')}</b> frames with K={sim_data.get('recovery_valid_samples_K', 4)} hysteresis. "
                    f"Newly restored hardware patterns achieved <b>{_fmt_pct(rs.get('mean_agreement'))}</b> spatial agreement "
                    f"(MAE <b>{_fmt_num(rs.get('mean_mae'), 3)}</b>, recalibration gain <b>{_fmt_num(rs.get('final_recalibration_gain'), 2)}x</b>).",
                    styles["body"],
                )
            )
            if sim_sit.get("recovery_revalidation_narrative"):
                story.append(Paragraph(sim_sit["recovery_revalidation_narrative"], styles["small"]))
        elif reval_single:
            rv_rows = [["Restored Sensor", "Info State", "Spatial Agreement", "MAE Residual", "Recalibration Gain", "Presence Delta"]]
            for s, rv in reval_single.items():
                rv_rows.append([
                    display_names.get(s, s),
                    str(rv.get("information_state", "REVALIDATED")),
                    _fmt_pct(rv.get("pattern_agreement")),
                    _fmt_num(rv.get("reconstruction_mae"), 3),
                    f"{_fmt_num(rv.get('applied_recalibration_gain'), 2)}x",
                    _fmt_num(rv.get("presence_delta"), 3),
                ])
            story.append(_styled_pdf_table(rv_rows, [85, 75, 78, 72, 85, 80], styles, header_bg=_C_TEAL))
        else:
            story.append(
                Paragraph(
                    "No sensor restoration or Recovery Clip simulation was executed before generating this report. "
                    "Use <i>Restore &amp; Revalidate</i> on Live Console or run a simulation on Recovery Timeline to verify post-outage agreement and recalibration gain.",
                    styles["body"],
                )
            )

        story.append(PageBreak())
        story.append(Paragraph("5. Operating Risk Tolerance, Recent Operator Runs &amp; Sign-Off Actions", styles["h2"]))
        per_mask = slices_data.get("per_mask_metrics") or []
        mask_chart = _build_mask_chart_drawing(per_mask, tau_label=tau_str, pack=pack)
        if mask_chart is not None:
            story.append(mask_chart)
            story.append(Spacer(1, 3 * mm))

        if recent_runs:
            story.append(Paragraph("Recent Inspected Operations &amp; Telemetry Ledger", styles["h2"]))
            r_rows = [["Run ID", f"{seq_label} / {frame_label}", "Verdict", "Tier", "Entropy H", "Info State"]]
            for rr in recent_runs[:7]:
                rr_sit = rr.get("situation_summary") or {}
                inf_st = rr_sit.get("overall_information_state") or ("UNCERTAIN" if rr.get("decision") == "ABSTAIN" else "OBSERVED")
                r_rows.append([
                    str(rr.get("run_id", "—"))[:16],
                    f"{rr.get('drive_id', '—')} / {str(rr.get('sample_id', '—'))[-9:]}",
                    str(rr.get("decision", "—")),
                    str(rr.get("support_tier", "—")),
                    _fmt_num(rr.get("uncertainty_score"), 3),
                    str(inf_st),
                ])
            story.append(_styled_pdf_table(r_rows, [86, 140, 58, 64, 51, 76], styles))
            story.append(Spacer(1, 4 * mm))

        story.append(Paragraph("6. Field Maintenance &amp; Safety Sign-Off Recommendations", styles["h2"]))
        s_stat = (selected_run or {}).get("sensor_status") or {}
        impaired = [display_names.get(s, s) for s in sensor_order if not (s_stat.get(s) or {}).get("available", True) or str((s_stat.get(s) or {}).get("state", "HEALTHY")) != "HEALTHY"]

        nt = pack.narrative_templates
        actions: List[List[str]] = [["Audit Check", "Measured Status", "Recommended Operator / Maintenance Action"]]
        if decision == "ABSTAIN":
            actions.append(["Autonomous Safety Override", "ABSTAIN Triggered (H >= τ)", nt.get("abstain_hallucination_guardrail", "Do NOT authorize autonomous actuation. Escalate to safe standby and restore core sensors.")])
        elif impaired:
            actions.append(["Impaired Hardware Triage", f"Degraded / Offline: {', '.join(impaired)}", "Schedule physical/optical inspection on impaired feed; operate under degraded speed envelope using surviving modalities."])
        else:
            actions.append([f"Nominal {n_sensors}-Sensor Health", "All Operational (OBSERVED / REVALIDATED)", nt.get("nominal_operation_note") or f"Telemetry quality and sync budgets pass pre-normalization thresholds; cleared for nominal operation under τ={tau_str}."])

        if info_state == "INFERRED":
            actions.append(["Epistemic Planning Guardrail", "Temporary AI Reconstruction Active", nt.get("inferred_planning_guardrail", "Restrict downstream planners from asserting fine direct sensory attributes until sensor re-entry.")])
        elif info_state == "REVALIDATED" or sim_data is not None:
            actions.append(["Post-Outage Revalidation Check", "Verified via Pattern Agreement & MAE", "Review recorded MAE residual and recalibration gain above before clearing incident ticket for return to nominal service."])
        else:
            actions.append(["Outage Readiness Verification", "No Active Fault Injected", "Validate failure & recovery tolerance periodically via Fault Stress Lab and Recovery Timeline prior to fleet dispatch."])

        story.append(_styled_pdf_table(actions, [115, 130, 230], styles, header_bg=_C_TEAL))
        return story
