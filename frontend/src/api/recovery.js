import { requestApiJson } from "./client.js";

export function simulateRecovery(payload = {}, signal) {
  return requestApiJson("/api/v1/recovery/simulate", {
    method: "POST",
    body: payload,
    signal,
  });
}

export function fetchRecoverySimulation(simId, signal) {
  return requestApiJson(`/api/v1/recovery/${encodeURIComponent(simId)}`, { signal });
}
