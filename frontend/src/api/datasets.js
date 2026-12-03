import { requestApiJson } from "./client.js";

export function fetchDatasets(signal) {
  return requestApiJson("/api/v1/datasets", { signal });
}

export function fetchPresets(signal) {
  return requestApiJson("/api/v1/presets", { signal });
}
