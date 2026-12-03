import { buildApiUrl, InferaApiError, requestApiJson } from "./client.js";

export function fetchEvaluation(signal) {
  return requestApiJson("/api/v1/evaluation", { signal });
}

export function previewRiskPolicy(threshold, signal) {
  return requestApiJson("/api/v1/evaluation/policy-preview", {
    method: "POST",
    body: { threshold },
    signal,
  });
}

export function getProjectReportPdfUrl({ sampleId, runId, simId, policyTau } = {}) {
  const qs = new URLSearchParams();
  if (sampleId) qs.set("sample_id", String(sampleId));
  if (runId) qs.set("run_id", String(runId));
  if (simId) qs.set("sim_id", String(simId));
  if (policyTau != null && Number.isFinite(Number(policyTau))) qs.set("tau", String(policyTau));
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return buildApiUrl(`/api/v1/report/pdf${suffix}`);
}

export async function downloadProjectReportPdf({ sampleId, runId, simId, policyTau } = {}) {
  const url = getProjectReportPdfUrl({ sampleId, runId, simId, policyTau });
  const response = await fetch(url, { method: "GET" });
  if (!response.ok) {
    throw new InferaApiError(`Failed generating operational PDF audit report (HTTP ${response.status}).`, response.status);
  }
  const blob = await response.blob();
  const objUrl = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = objUrl;
  a.download = "INFERA_Sensor_Incident_Audit_Report.pdf";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(objUrl);
}
