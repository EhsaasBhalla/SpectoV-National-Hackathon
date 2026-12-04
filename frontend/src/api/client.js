/**
 * Shared HTTP client wrapper for the INFERA Flask backend.
 * Zero build-time secrets: runtime admin tokens stay in memory / sessionStorage only.
 */

const ADMIN_TOKEN_STORAGE_KEY = "infera_admin_token";
const USER_TOKEN_STORAGE_KEY = "infera_user_session_token";
const SESSION_ID_STORAGE_KEY = "infera_session_key";

const rawBaseUrl =
  (typeof import.meta !== "undefined" && import.meta.env && import.meta.env.VITE_API_BASE_URL) || "";

export const API_BASE_URL = String(rawBaseUrl).replace(/\/+$/, "");

let memoryAdminToken = "";
let memoryUserToken = "";

export class InferaApiError extends Error {
  constructor(message, status = 0, code = "api_error", fields = null) {
    super(message);
    this.name = "InferaApiError";
    this.status = status;
    this.code = code;
    this.fields = fields && typeof fields === "object" ? fields : null;
  }
}

export function buildApiUrl(path) {
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE_URL}${cleanPath}`;
}

export function getAdminToken() {
  if (memoryAdminToken) return memoryAdminToken;
  try {
    return window.sessionStorage.getItem(ADMIN_TOKEN_STORAGE_KEY) || "";
  } catch {
    return "";
  }
}

export function setAdminToken(token) {
  const clean = String(token || "").trim();
  memoryAdminToken = clean;
  try {
    if (clean) {
      window.sessionStorage.setItem(ADMIN_TOKEN_STORAGE_KEY, clean);
    } else {
      window.sessionStorage.removeItem(ADMIN_TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage restriction cleanly
  }
}

export function getSessionToken() {
  if (memoryUserToken) return memoryUserToken;
  try {
    return window.sessionStorage.getItem(USER_TOKEN_STORAGE_KEY) || "";
  } catch {
    return "";
  }
}

export function setSessionToken(token) {
  const clean = String(token || "").trim();
  memoryUserToken = clean;
  try {
    if (clean) {
      window.sessionStorage.setItem(USER_TOKEN_STORAGE_KEY, clean);
    } else {
      window.sessionStorage.removeItem(USER_TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage restriction cleanly
  }
}

export function getSessionKey() {
  try {
    let existing = window.sessionStorage.getItem(SESSION_ID_STORAGE_KEY);
    if (!existing) {
      existing = `sess_${Math.random().toString(36).slice(2, 10)}`;
      window.sessionStorage.setItem(SESSION_ID_STORAGE_KEY, existing);
    }
    return existing;
  } catch {
    return "default";
  }
}

export async function requestApiJson(path, options = {}) {
  const { method = "GET", body, signal, admin = false, auth = false, timeoutMs = 15000 } = options;

  const controller = new AbortController();
  let timedOut = false;
  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const onExternalAbort = () => controller.abort();
  signal?.addEventListener("abort", onExternalAbort, { once: true });
  if (signal?.aborted) onExternalAbort();

  const headers = new Headers({
    Accept: "application/json",
    "X-Session-Key": getSessionKey(),
  });
  if (admin) {
    const token = getAdminToken();
    if (token) {
      headers.set("X-Admin-Token", token);
    }
  }
  if (auth) {
    const userTok = getSessionToken();
    if (userTok) {
      headers.set("X-Session-Token", userTok);
    }
  }

  const init = { method, headers, credentials: "include", signal: controller.signal };
  if (body !== undefined) {
    headers.set("Content-Type", "application/json");
    init.body = JSON.stringify(body);
  }

  try {
    const response = await fetch(buildApiUrl(path), init);
    const raw = await response.text();
    let payload = null;
    if (raw) {
      try {
        payload = JSON.parse(raw);
      } catch {
        payload = { detail: raw };
      }
    }

    if (!response.ok) {
      const detail =
        (payload && typeof payload === "object" && (payload.detail || payload.message || payload.error)) ||
        `Service returned HTTP ${response.status}.`;
      const code = (payload && typeof payload === "object" && payload.error) || "http_error";
      const fields = payload && typeof payload === "object" ? payload.fields || null : null;
      throw new InferaApiError(String(detail), response.status, String(code), fields);
    }

    return payload;
  } catch (err) {
    if (timedOut) {
      throw new InferaApiError("Request to INFERA backend timed out.", 408, "timeout");
    }
    if (err instanceof InferaApiError) throw err;
    if (controller.signal.aborted) throw err;
    throw new InferaApiError("INFERA Flask backend could not be reached.", 0, "network_error");
  } finally {
    window.clearTimeout(timer);
    signal?.removeEventListener("abort", onExternalAbort);
  }
}
