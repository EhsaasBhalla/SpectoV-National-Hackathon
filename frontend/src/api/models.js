import { requestApiJson } from "./client.js";

export function fetchModels(signal) {
  return requestApiJson("/api/v1/models", { signal });
}

export function fetchActiveModel(signal) {
  return requestApiJson("/api/v1/models/active", { signal });
}

export function fetchModelAudit(limit = 50, signal) {
  return requestApiJson(`/api/v1/models/audit?limit=${encodeURIComponent(String(limit))}`, { signal });
}

export function activateModel(payload, signal) {
  return requestApiJson("/api/v1/admin/models/activate", {
    method: "POST",
    body: payload,
    admin: true,
    signal,
    timeoutMs: 45000,
  });
}

export function refreshModel(signal) {
  return requestApiJson("/api/v1/admin/models/refresh", {
    method: "POST",
    body: {},
    admin: true,
    signal,
    timeoutMs: 45000,
  });
}

export function rollbackModel(signal) {
  return requestApiJson("/api/v1/admin/models/rollback", {
    method: "POST",
    body: {},
    admin: true,
    signal,
    timeoutMs: 45000,
  });
}

export function compareModels(payload, signal) {
  return requestApiJson("/api/v1/models/compare", {
    method: "POST",
    body: payload,
    signal,
    timeoutMs: 45000,
  });
}
