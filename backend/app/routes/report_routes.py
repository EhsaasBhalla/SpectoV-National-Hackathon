"""Downloadable Operational Sensor Intelligence & Epistemic Audit PDF report endpoint."""

from __future__ import annotations

import io
from flask import Blueprint, request, send_file

from app.extensions import get_container

report_bp = Blueprint("report", __name__, url_prefix="/api/v1")


@report_bp.get("/report/pdf")
def download_project_report_pdf():
    c = get_container()
    sample_id = request.args.get("sample_id") or None
    run_id = request.args.get("run_id") or None
    sim_id = request.args.get("sim_id") or None
    tau_raw = request.args.get("tau")
    policy_tau = None
    if tau_raw is not None and str(tau_raw).strip():
        try:
            policy_tau = max(0.1, min(0.99, float(tau_raw)))
        except ValueError:
            policy_tau = None

    pdf_bytes = c.report_service.build_project_pdf(
        sample_id=sample_id,
        run_id=run_id,
        sim_id=sim_id,
        policy_tau=policy_tau,
    )
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="INFERA_Sensor_Incident_Audit_Report.pdf",
        max_age=0,
    )
