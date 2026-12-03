import { requestApiJson } from "./client.js";

export function fetchHealth(signal) {
  return requestApiJson("/api/v1/health", { signal });
}
