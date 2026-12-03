import { buildApiUrl, requestApiJson } from "./client.js";

export function fetchDrives(signal) {
  return requestApiJson("/api/v1/drives", { signal });
}

export function fetchSamples({ driveId = "", split = "", limit = 100, offset = 0 } = {}, signal) {
  const qs = new URLSearchParams();
  if (driveId) qs.set("drive_id", driveId);
  if (split) qs.set("split", split);
  qs.set("limit", String(limit));
  qs.set("offset", String(offset));
  return requestApiJson(`/api/v1/samples?${qs.toString()}`, { signal });
}

export function fetchSampleDetail(sampleId, signal) {
  return requestApiJson(`/api/v1/samples/${encodeURIComponent(sampleId)}`, { signal });
}

export function fetchSampleSensorStatus(sampleId, signal) {
  return requestApiJson(`/api/v1/samples/${encodeURIComponent(sampleId)}/sensor-status`, { signal });
}

function _buildPreviewPath(sampleId, modality, { corruptionType = "", severity = 1, seed = 42 } = {}) {
  const qs = new URLSearchParams();
  if (corruptionType && corruptionType !== "none") {
    qs.set("corruption_type", corruptionType);
    qs.set("severity", String(severity));
    qs.set("seed", String(seed));
  }
  const suffix = qs.toString() ? `?${qs.toString()}` : "";
  return `/api/v1/samples/${encodeURIComponent(sampleId)}/preview/${encodeURIComponent(modality)}${suffix}`;
}

export function getSamplePreviewUrl(sampleId, modality, opts = {}) {
  return buildApiUrl(_buildPreviewPath(sampleId, modality, opts));
}

export function fetchSamplePreviewJson(sampleId, modality, opts = {}, signal) {
  return requestApiJson(_buildPreviewPath(sampleId, modality, opts), { signal });
}
