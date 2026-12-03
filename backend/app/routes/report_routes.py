"""Downloadable technical & product PDF project report endpoint."""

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

    pdf_bytes = c.report_service.build_project_pdf(
        sample_id=sample_id,
        run_id=run_id,
        sim_id=sim_id,
    )
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name="SenseFusion_INFERA_Project_Report.pdf",
        max_age=0,
    )
