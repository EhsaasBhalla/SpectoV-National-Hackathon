import { requestApiJson } from "./client.js";

export function registerUser(
  { fullName, email, password, confirmPassword, organization = "INFERA Observatory", role = "operator" },
  signal,
) {
  return requestApiJson("/api/v1/auth/register", {
    method: "POST",
    body: {
      full_name: fullName,
      email,
      password,
      confirm_password: confirmPassword,
      organization,
      role,
    },
    signal,
  });
}

export function loginUser({ email, password }, signal) {
  return requestApiJson("/api/v1/auth/login", {
    method: "POST",
    body: { email, password },
    signal,
  });
}

export function fetchCurrentUser(signal) {
  return requestApiJson("/api/v1/auth/me", {
    auth: true,
    signal,
  });
}

export function logoutUser(signal) {
  return requestApiJson("/api/v1/auth/logout", {
    method: "POST",
    body: {},
    auth: true,
    signal,
  });
}
