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


class ProjectReportService:
    """Builds a real-world Operational Sensor Incident & Epistemic Audit PDF from tested live state."""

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
    ) -> bytes:
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=A4,
            leftMargin=16 * mm,
            rightMargin=16 * mm,
            topMargin=18 * mm,
            bottomMargin=16 * mm,
            title=f"{PROJECT_NAME.upper()} — Operational Sensor Incident & Epistemic Audit Report",
            author="INFERA Perception Safety & Operations",
        )

        styles = getSampleStyleSheet()
        s_h1 = ParagraphStyle("InfH1", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=15.5, textColor=_C_NAVY, spaceAfter=4)
        s_h2 = ParagraphStyle("InfH2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.0, textColor=_C_TEAL, spaceBefore=9, spaceAfter=4)
        s_body = ParagraphStyle("InfBody", parent=styles["Normal"], fontName="Helvetica", fontSize=8.7, leading=13, textColor=_C_SLATE, spaceAfter=5)
        s_small = ParagraphStyle("InfSmall", parent=styles["Normal"], fontName="Helvetica", fontSize=7.5, leading=11, textColor=_C_MUTED, spaceAfter=4)
        s_tbl = ParagraphStyle("InfTbl", parent=styles["Normal"], fontName="Helvetica", fontSize=7.5, leading=10.5, textColor=_C_NAVY)
        s_tbl_hdr = ParagraphStyle("InfTblHdr", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=7.6, leading=10.5, textColor=colors.white)

        def _styled_table(data: List[List[Any]], col_widths: List[float], header_bg=_C_NAVY) -> Table:
            wrapped = [
                [
                    Paragraph(str(cell), s_tbl_hdr if row_idx == 0 else s_tbl)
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

        def _draw_chrome(canvas, _doc):
            canvas.saveState()
            canvas.setStrokeColor(_C_BORDER)
            canvas.line(16 * mm, A4[1] - 13 * mm, A4[0] - 16 * mm, A4[1] - 13 * mm)
            canvas.setFont("Helvetica-Bold", 7.4)
            canvas.setFillColor(_C_TEAL)
            canvas.drawString(16 * mm, A4[1] - 11 * mm, "INFERA · SENSOR INCIDENT & EPISTEMIC AUDIT REPORT")
            canvas.setFont("Helvetica", 7.2)
            canvas.setFillColor(_C_MUTED)
            canvas.drawRightString(A4[0] - 16 * mm, A4[1] - 11 * mm, "Prepared for Perception Safety & Operations Lead")
            canvas.line(16 * mm, 12 * mm, A4[0] - 16 * mm, 12 * mm)
            canvas.drawString(16 * mm, 8.5 * mm, f"Issued {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · Operational Audit Record")
            canvas.drawRightString(A4[0] - 16 * mm, 8.5 * mm, f"Page {canvas.getPageNumber()}")
            canvas.restoreState()

        # Gather exact user-tested session context cleanly without failing on transient DB drops
        active_bundle = self.model_manager.get_active_bundle()
        pack = active_bundle.domain_pack if active_bundle is not None else self.replay.get_domain_pack()
        display_names = pack.sensor_display_names
        sensor_order = pack.sensor_order
        n_sensors = len(sensor_order)
        seq_label = pack.terminology.get("sequence_label", "Drive")
        frame_label = pack.terminology.get("sample_label", "Frame")

        meta = self.model_manager.get_active_metadata() or {}
        cal_data = self.evaluation.get_calibration()
        slices_data = self.evaluation.get_slice_breakdown()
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

        # If selected run isn't yet present on fresh DB, run non-persisted live audit for the requested sample so report stays grounded in live model evaluation
        if selected_run is None and target_sid and self.model_manager.get_active_bundle() is not None:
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
        effective_tau = policy_tau if policy_tau is not None else cal_data.get("abstain_uncertainty_threshold", 0.92)
        try:
            tau_str = f"{float(effective_tau):.2f}"
        except Exception:
            tau_str = "0.92"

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

        # === PAGE 1: Executive Incident Summary, Scene Captures & Telemetry Audit ===
        story.append(Paragraph("Operational Sensor Intelligence & Epistemic Audit Report", s_h1))
        story.append(
            Paragraph(
                "<b>Target Role:</b> Perception Safety Engineer &amp; Fleet Operations Lead &nbsp;|&nbsp; "
                f"<b>Model Policy:</b> {meta.get('model_ref', 'standby')} (T={cal_data.get('temperature', 1.0)}, τ_abstain={tau_str})",
                s_small,
            )
        )
        story.append(Spacer(1, 2 * mm))

        ctx_rows = [
            [f"Audited {seq_label}", str(active_drive), f"Audited {frame_label}", str(target_sid or "—")],
            ["Run Record", str((selected_run or {}).get("run_id") or "Live preview"), "Recovery Sim", str((sim_data or {}).get("sim_id") or "Not triggered in session")],
            ["Operational Verdict", f"{decision} ({(selected_run or {}).get('support_tier', '—')})", "Information State", info_state],
            ["Calibrated Certainty", f"{conf_pct if conf_pct is not None else '—'}% (H={_fmt_num(uncert, 3)})", "Runtime Latency", f"{_fmt_num((selected_run or {}).get('latency_ms'), 2)} ms"],
        ]
        story.append(_styled_table(ctx_rows, [85, 152, 85, 153], header_bg=_C_TEAL))
        story.append(Spacer(1, 4 * mm))

        story.append(Paragraph("1. Situational Assessment & Operational Decision Brief", s_h2))
        if sit:
            story.append(Paragraph(f"<b>Assessment:</b> {sit.get('headline', '—')}", s_body))
            story.append(Paragraph(str(sit.get("environmental_situation", "")), s_body))
            story.append(Paragraph(f"<b>Sensor Posture:</b> {sit.get('sensor_availability_narrative', '—')}", s_body))
            story.append(Paragraph(f"<b>Lost Direct Evidence:</b> {sit.get('lost_information', '—')}", s_body))
            story.append(Paragraph(f"<b>Confidence &amp; Uncertainty:</b> {sit.get('confidence_and_uncertainty_narrative', '—')}", s_body))
        else:
            story.append(Paragraph("Run a frame inspection or failure stress test to populate situational AI findings.", s_body))

        story.append(Paragraph(f"2. Captured Sensor Views &amp; {n_sensors}-Modality Telemetry Health", s_h2))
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
                    hdr_cells.append(Paragraph(f"<b>{display_names.get(vm, vm)} ({target_sid} — {v_note})</b>", s_small))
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
                s_rows.append(
                    [
                        display_names.get(s, s),
                        str(entry.get("state", "—")),
                        str(entry.get("information_state") or entry.get("telemetry_status") or "—"),
                        _fmt_num(entry.get("quality"), 3),
                        _fmt_num(entry.get("gate_weight"), 3),
                        str(reason)[:44],
                    ]
                )
            story.append(_styled_table(s_rows, [86, 66, 74, 52, 62, 135]))
            story.append(Spacer(1, 4 * mm))
            gate_chart = _build_live_gate_chart(s_stat, base_stat if base_stat else None, pack=pack)
            if gate_chart is not None:
                story.append(gate_chart)
                story.append(Spacer(1, 3 * mm))

        # Section 3: Missing-Sensor Reconstruction, Counterfactual Impact & Safety Boundaries
        story.append(Paragraph("3. Missing-Sensor Reconstruction, Counterfactual Impact & Safety Boundaries", s_h2))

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
                rec_rows.append(
                    [
                        display_names.get(mod_id, mod_id),
                        str(rec.get("information_state", "INFERRED")),
                        contributors or "Insufficient cross-modal evidence",
                        spatial_txt,
                        _fmt_pct(rec.get("reconstruction_confidence")),
                    ]
                )
            story.append(_styled_table(rec_rows, [72, 62, 136, 150, 55], header_bg=_C_BLUE))
            story.append(Spacer(1, 3 * mm))

            limits_bullets = [
                f"• <b>{display_names.get(m, m)}:</b> {r.get('limitations', 'Estimated proxy — verify optically/physically when restored.')}"
                for m, r in recon_mods.items()
            ]
            story.append(Paragraph("<b>Critical Non-Observed Boundaries (Do Not Treat as Direct Measurement):</b><br/>" + "<br/>".join(limits_bullets), s_body))
        else:
            story.append(
                Paragraph(
                    f"All active modalities in run {(selected_run or {}).get('run_id', 'preview')} met direct signal health criteria — "
                    "no temporary cross-modal reconstruction proxy was required. (Trigger a camera/LiDAR fault scenario to audit fallback reconstruction behavior.)",
                    s_body,
                )
            )

        baseline_snap = (selected_run or {}).get("baseline")
        if isinstance(baseline_snap, dict):
            story.append(Paragraph("Fault Stress Impact (Clean Baseline vs. Tested Outage Condition)", s_h2))
            b_unc = float(baseline_snap.get("uncertainty_score", 0.0))
            m_unc = float((selected_run or {}).get("uncertainty_score", 0.0))
            delta_h = m_unc - b_unc
            cf_rows = [
                ["Audit Dimension", "Clean Baseline", "Under Tested Fault", "Operational Delta"],
                ["Decision Verdict", str(baseline_snap.get("decision", "—")), decision, "SAFE ABSTAIN TRIGGERED" if decision == "ABSTAIN" and baseline_snap.get("decision") == "ESTIMATE" else "Continuity Preserved"],
                ["Support Tier", str(baseline_snap.get("support_tier", "—")), str((selected_run or {}).get("support_tier", "—")), "Reweighted surviving streams"],
                ["Normalized Entropy H", _fmt_num(b_unc, 4), _fmt_num(m_unc, 4), f"{'+' if delta_h >= 0 else ''}{delta_h:.4f}"],
            ]
            story.append(_styled_table(cf_rows, [110, 115, 115, 135]))
            story.append(Spacer(1, 3 * mm))

        story.append(Paragraph("4. Sensor Recovery Hysteresis & Revalidation Audit", s_h2))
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
                    s_body,
                )
            )
            if sim_sit.get("recovery_revalidation_narrative"):
                story.append(Paragraph(sim_sit["recovery_revalidation_narrative"], s_small))
        elif reval_single:
            rv_rows = [["Restored Sensor", "Info State", "Spatial Agreement", "MAE Residual", "Recalibration Gain", "Presence Delta"]]
            for s, rv in reval_single.items():
                rv_rows.append(
                    [
                        display_names.get(s, s),
                        str(rv.get("information_state", "REVALIDATED")),
                        _fmt_pct(rv.get("pattern_agreement")),
                        _fmt_num(rv.get("reconstruction_mae"), 3),
                        f"{_fmt_num(rv.get('applied_recalibration_gain'), 2)}x",
                        _fmt_num(rv.get("presence_delta"), 3),
                    ]
                )
            story.append(_styled_table(rv_rows, [85, 75, 78, 72, 85, 80], header_bg=_C_TEAL))
        else:
            story.append(
                Paragraph(
                    "No sensor restoration or Recovery Clip simulation was executed before generating this report. "
                    "Use <i>Restore &amp; Revalidate</i> on Live Console or run a simulation on Recovery Timeline to verify post-outage agreement and recalibration gain.",
                    s_body,
                )
            )

        # === PAGE 3: Operational Risk Envelope, Audit Trail & Sign-Off Actions ===
        story.append(PageBreak())
        story.append(Paragraph("5. Operating Risk Tolerance, Recent Operator Runs & Sign-Off Actions", s_h2))
        per_mask = slices_data.get("per_mask_metrics") or []
        mask_chart = _build_mask_chart_drawing(per_mask, tau_label=tau_str, pack=pack)
        if mask_chart is not None:
            story.append(mask_chart)
            story.append(Spacer(1, 3 * mm))

        if recent_runs:
            story.append(Paragraph("Recent Inspected Operations & Telemetry Ledger", s_h2))
            r_rows = [["Run ID", f"{seq_label} / {frame_label}", "Verdict", "Tier", "Entropy H", "Info State"]]
            for rr in recent_runs[:7]:
                rr_sit = rr.get("situation_summary") or {}
                inf_st = rr_sit.get("overall_information_state") or ("UNCERTAIN" if rr.get("decision") == "ABSTAIN" else "OBSERVED")
                r_rows.append(
                    [
                        str(rr.get("run_id", "—"))[:16],
                        f"{rr.get('drive_id', '—')} / {str(rr.get('sample_id', '—'))[-9:]}",
                        str(rr.get("decision", "—")),
                        str(rr.get("support_tier", "—")),
                        _fmt_num(rr.get("uncertainty_score"), 3),
                        str(inf_st),
                    ]
                )
            story.append(_styled_table(r_rows, [86, 140, 58, 64, 51, 76]))
            story.append(Spacer(1, 4 * mm))

        # Concrete role-based sign-off guidance grounded strictly in tested outcome
        story.append(Paragraph("6. Field Maintenance & Safety Sign-Off Recommendations", s_h2))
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

        story.append(_styled_table(actions, [115, 130, 230], header_bg=_C_TEAL))

        doc.build(story, onFirstPage=_draw_chrome, onLaterPages=_draw_chrome)
        return buf.getvalue()
