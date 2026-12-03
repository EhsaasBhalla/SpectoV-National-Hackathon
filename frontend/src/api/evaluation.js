import { requestApiJson } from "./client.js";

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
