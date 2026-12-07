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

const REPORT_FILENAMES = {
  incident: "INFERA_Sensor_Incident_Audit_Report.pdf",
  policy: "INFERA_Policy_And_Dataset_Audit_Report.pdf",
  recovery: "INFERA_Recovery_Hysteresis_Audit_Report.pdf",
  models: "INFERA_Model_Registry_Governance_Report.pdf",
};

export function getProjectReportPdfUrl({ sampleId, runId, simId, policyTau, scope } = {}) {
  const qs = new URLSearchParams();
  if (scope && scope !== "incident") qs.set("scope", String(scope));
  if (sampleId) qs.set("sample_id", String(sampleId));
  if (runId) qs.set("run_id", String(runId));
  if (simId) qs.set("sim_id", String(simId));
  if (policyTau != null && Number.isFinite(Number(policyTau))) qs.set("tau", String(policyTau));
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return buildApiUrl(`/api/v1/report/pdf${suffix}`);
}

export async function downloadProjectReportPdf({ sampleId, runId, simId, policyTau, scope = "incident" } = {}) {
  const url = getProjectReportPdfUrl({ sampleId, runId, simId, policyTau, scope });
  const response = await fetch(url, { method: "GET" });
  if (!response.ok) {
    throw new InferaApiError(`Failed generating operational PDF audit report (HTTP ${response.status}).`, response.status);
  }
  const blob = await response.blob();
  const objUrl = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = objUrl;
  a.download = REPORT_FILENAMES[scope] || REPORT_FILENAMES.incident;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(objUrl);
}
