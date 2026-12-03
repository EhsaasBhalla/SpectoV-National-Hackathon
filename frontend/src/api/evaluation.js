import { requestApiJson } from "./client.js";

export function fetchEvaluation(signal) {
  return requestApiJson("/api/v1/evaluation", { signal });
}
