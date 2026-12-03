import { requestApiJson } from "./client.js";

export function runSampleInference(sampleId, payload = {}, signal) {
  return requestApiJson(`/api/v1/inference/${encodeURIComponent(sampleId)}`, {
    method: "POST",
    body: payload,
    signal,
  });
}

export function fetchRuns({ driveId = "", sampleId = "", decision = "", limit = 25, offset = 0 } = {}, signal) {
  const qs = new URLSearchParams();
  if (driveId) qs.set("drive_id", driveId);
  if (sampleId) qs.set("sample_id", sampleId);
  if (decision) qs.set("decision", decision);
  qs.set("limit", String(limit));
  qs.set("offset", String(offset));
  return requestApiJson(`/api/v1/runs?${qs.toString()}`, { signal });
}

export function fetchRunDetail(runId, signal) {
  return requestApiJson(`/api/v1/runs/${encodeURIComponent(runId)}`, { signal });
}

export function fetchRunProvenance(runId, signal) {
  return requestApiJson(`/api/v1/provenance/${encodeURIComponent(runId)}`, { signal });
}
