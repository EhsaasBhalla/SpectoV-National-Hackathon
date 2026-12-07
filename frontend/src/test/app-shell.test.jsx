import fs from "node:fs";
import path from "node:path";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { createMemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import { App } from "../app/App.jsx";
import { routesConfig } from "../app/router.jsx";
import {
  InferaApiError,
  getAdminToken,
  getSessionToken,
  setAdminToken,
  setSessionToken,
} from "../api/client.js";
import { fetchEvaluation } from "../api/evaluation.js";
import { activateModel } from "../api/models.js";
import { simulateRecovery } from "../api/recovery.js";
import { getSamplePreviewUrl } from "../api/samples.js";

function _walkFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(..._walkFiles(full));
    else out.push(full);
  }
  return out;
}

describe("INFERA frontend observatory, Sensor Monitor, Profiles & API integration", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    setAdminToken("");
    setSessionToken("");
    window.sessionStorage.clear();
    window.localStorage.clear();
    document.documentElement.dataset.theme = "dark";
    delete document.startViewTransition;
    delete document.documentElement.animate;
  });

  it("enforces pure JavaScript + Vanilla CSS Modules (no TypeScript or Tailwind)", () => {
    const srcDir = path.resolve(process.cwd(), "src");
    const files = _walkFiles(srcDir);
    const tsFiles = files.filter((f) => /\.(ts|tsx)$/.test(f));
    expect(tsFiles).toEqual([]);
    const pkg = fs.readFileSync(path.resolve(process.cwd(), "package.json"), "utf-8");
    expect(pkg).not.toMatch(/tailwindcss|typescript|shadcn/i);
  });

  it("stores admin tokens strictly in runtime sessionStorage cleanly", () => {
    expect(getAdminToken()).toBe("");
    setAdminToken("runtime-operator-secret-123");
    expect(getAdminToken()).toBe("runtime-operator-secret-123");
    setAdminToken("");
    expect(getAdminToken()).toBe("");
    const err = new InferaApiError("Unauthorized", 401, "unauthorized");
    expect(err.status).toBe(401);
  });

  it("renders interactive LandingPage with local SensorConstellation cycle and self-contained graphics", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ api_ready: false }), { status: 200 })),
    );

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/"] });
    render(<App router={router} />);

    expect(screen.getByText(/What happens when a sensor goes silent\?/i)).toBeInTheDocument();
    expect(screen.getByText("All 6 Synchronized")).toBeInTheDocument();

    const lidarNode = screen.getByRole("button", { name: /Cycle simulated state of LiDAR/i });
    fireEvent.click(lidarNode);
    expect(screen.getByRole("button", { name: /Cycle simulated state of LiDAR/i })).toHaveAttribute("data-state", "missing");
  });

  it("renders LoginPage with full frontend/backend validation, signup, login, demo sign-in, and sign out", async () => {
    const authCalls = [];
    const mockFetch = vi.fn(async (url, init) => {
      const target = String(url);
      const method = init?.method || "GET";
      const jsonRes = (data, status = 200) =>
        new Response(JSON.stringify(data), {
          status,
          headers: { "Content-Type": "application/json" },
        });

      if (target.endsWith("/api/v1/auth/register") && method === "POST") {
        const body = JSON.parse(init.body);
        authCalls.push({ path: "/register", body });
        return jsonRes(
          {
            authenticated: true,
            token: "tok_signup_123",
            user: {
              id: "usr_1",
              full_name: body.full_name,
              email: body.email.toLowerCase(),
              role: body.role,
              organization: body.organization,
            },
          },
          201,
        );
      }
      if (target.endsWith("/api/v1/auth/login") && method === "POST") {
        const body = JSON.parse(init.body);
        authCalls.push({ path: "/login", body });
        if (body.password === "WrongPass1") {
          return jsonRes({ error: "invalid_credentials", detail: "Invalid email or password." }, 401);
        }
        return jsonRes({
          authenticated: true,
          token: "tok_login_456",
          user: { id: "usr_demo", full_name: "Demo Operator", email: body.email, role: "operator" },
        });
      }
      if (target.endsWith("/api/v1/auth/logout") && method === "POST") {
        authCalls.push({ path: "/logout", tok: init?.headers?.get("X-Session-Token") });
        return jsonRes({ status: "logged_out", revoked: true });
      }
      if (target.endsWith("/api/v1/health")) {
        return jsonRes({ status: "ok", api_ready: true, model_ready: true, database: { mode: "postgres", connected: true } });
      }
      if (target.endsWith("/api/v1/datasets")) return jsonRes({ dataset_profiles: [] });
      if (target.endsWith("/api/v1/presets")) return jsonRes({ corruption_presets: {} });
      if (target.endsWith("/api/v1/drives")) return jsonRes({ drives: [] });
      if (target.endsWith("/api/v1/models")) return jsonRes({ models: [] });
      if (target.startsWith("/api/v1/runs")) return jsonRes({ runs: [] });
      if (target.startsWith("/api/v1/samples?")) return jsonRes({ total: 0, samples: [] });
      return jsonRes({});
    });

    vi.stubGlobal("fetch", mockFetch);

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/login"] });
    render(<App router={router} />);

    expect(screen.getByRole("heading", { name: /Sign in to INFERA\./i })).toBeInTheDocument();
    expect(screen.getByText(/One core\. Changing evidence\./i)).toBeInTheDocument();

    // 1) Client-side validation catches empty/bad email before network request
    fireEvent.change(screen.getByLabelText(/Operator Email/i), { target: { value: "invalid-email" } });
    fireEvent.click(screen.getByRole("button", { name: /Enter Console/i }));
    expect(screen.getByText(/Enter a valid email address/i)).toBeInTheDocument();
    expect(authCalls).toHaveLength(0);

    // 2) Wrong credentials trigger backend HTTP 401 banner cleanly
    fireEvent.change(screen.getByLabelText(/Operator Email/i), { target: { value: "ada@infera.ai" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "WrongPass1" } });
    fireEvent.click(screen.getByRole("button", { name: /Enter Console/i }));
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/Invalid email or password/i);
    });

    // 3) Switch to Create Account -> test client validation -> submit valid signup -> signs in cleanly
    fireEvent.click(screen.getByRole("tab", { name: "Create Account" }));
    fireEvent.change(screen.getByLabelText(/Full Name/i), { target: { value: "A" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "weak" } });
    fireEvent.change(screen.getByLabelText("Confirm Password"), { target: { value: "mismatch" } });
    fireEvent.click(screen.getByRole("button", { name: /Create Operator Account/i }));

    expect(screen.getByText(/Full name must be between 2 and 80 characters/i)).toBeInTheDocument();
    expect(screen.getByText(/Passwords do not match/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText(/Full Name/i), { target: { value: "Ada Lovelace" } });
    fireEvent.change(screen.getByLabelText(/Operator Email/i), { target: { value: "ada@infera.ai" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "StrongPass9" } });
    fireEvent.change(screen.getByLabelText("Confirm Password"), { target: { value: "StrongPass9" } });
    fireEvent.click(screen.getByRole("button", { name: /Create Operator Account/i }));

    await waitFor(() => {
      expect(getSessionToken()).toBe("tok_signup_123");
      expect(screen.getByText(/Signed in as/i)).toBeInTheDocument();
      expect(screen.getByText(/Ada Lovelace/i)).toBeInTheDocument();
    });

    // 4) Sign out revokes session cleanly in backend and removes user banner
    fireEvent.click(screen.getByRole("button", { name: /Sign Out/i }));
    await waitFor(() => {
      expect(getSessionToken()).toBe("");
      expect(authCalls.some((c) => c.path === "/logout" && c.tok === "tok_signup_123")).toBe(true);
    });
  });

  it("verifies stored session token via /api/v1/auth/me in AppShell and signs out cleanly", async () => {
    setSessionToken("tok_persisted_789");
    let loggedOut = false;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url, init) => {
        const target = String(url);
        const jsonOk = (data) =>
          new Response(JSON.stringify(data), {
            status: 200,
            headers: { "Content-Type": "application/json" },
          });
        if (target.endsWith("/api/v1/auth/me")) {
          return jsonOk({
            authenticated: true,
            user: { full_name: "Ada Lovelace", email: "ada@infera.ai", role: "operator" },
          });
        }
        if (target.endsWith("/api/v1/auth/logout")) {
          loggedOut = init?.headers?.get("X-Session-Token") === "tok_persisted_789";
          return jsonOk({ status: "logged_out", revoked: true });
        }
        if (target.endsWith("/api/v1/health")) {
          return jsonOk({ status: "ok", api_ready: true, model_ready: true, database: { mode: "postgres", connected: true } });
        }
        if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: [] });
        if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: {} });
        if (target.endsWith("/api/v1/drives")) return jsonOk({ drives: [] });
        if (target.endsWith("/api/v1/models")) return jsonOk({ models: [] });
        if (target.startsWith("/api/v1/runs")) return jsonOk({ runs: [] });
        if (target.startsWith("/api/v1/samples?")) return jsonOk({ total: 0, samples: [] });
        return jsonOk({});
      }),
    );

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/overview"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByText(/Ada Lovelace/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Sign out/i }));
    await waitFor(() => {
      expect(loggedOut).toBe(true);
      expect(getSessionToken()).toBe("");
    });
  });

  it("toggles circular theme reveal centered on the toggle button and persists preference", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url) => {
        const target = String(url);
        if (target.endsWith("/api/v1/health")) {
          return new Response(
            JSON.stringify({ status: "ok", api_ready: true, model_ready: true, database: { mode: "postgres", connected: true } }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        return new Response(JSON.stringify({}), { status: 200, headers: { "Content-Type": "application/json" } });
      }),
    );

    document.startViewTransition = vi.fn((cb) => {
      cb();
      return { ready: Promise.resolve(), finished: Promise.resolve() };
    });

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/"] });
    render(<App router={router} />);

    const toggleBtn = screen.getByTestId("theme-toggle-btn");
    const origInnerW = window.innerWidth;
    const origInnerH = window.innerHeight;
    Object.defineProperty(window, "innerWidth", { value: 1000, configurable: true });
    Object.defineProperty(window, "innerHeight", { value: 800, configurable: true });

    const rectSpy = vi.spyOn(toggleBtn, "getBoundingClientRect").mockReturnValue({
      left: 880,
      top: 20,
      width: 40,
      height: 40,
      right: 920,
      bottom: 60,
    });

    expect(document.documentElement.dataset.theme).toBe("dark");
    fireEvent.click(toggleBtn);

    await waitFor(() => {
      expect(document.documentElement.dataset.theme).toBe("light");
      expect(window.localStorage.getItem("infera_theme")).toBe("light");
      expect(document.startViewTransition).toHaveBeenCalledTimes(1);
      expect(document.documentElement.style.getPropertyValue("--sf-vt-x")).toBe("90%");
      expect(document.documentElement.style.getPropertyValue("--sf-vt-y")).toBe("5%");
      expect(Number.parseFloat(document.documentElement.style.getPropertyValue("--sf-vt-r"))).toBeGreaterThan(100);
      expect(document.documentElement.classList.contains("sf-theme-transitioning")).toBe(false);
    });

    // Moving the button dynamically shifts the percentage reveal origin on every subsequent toggle
    rectSpy.mockReturnValue({
      left: 930,
      top: 20,
      width: 40,
      height: 40,
      right: 970,
      bottom: 60,
    });
    fireEvent.click(toggleBtn);

    await waitFor(() => {
      expect(document.documentElement.dataset.theme).toBe("dark");
      expect(document.startViewTransition).toHaveBeenCalledTimes(2);
      expect(document.documentElement.style.getPropertyValue("--sf-vt-x")).toBe("95%");
      expect(document.documentElement.style.getPropertyValue("--sf-vt-y")).toBe("5%");
      expect(document.documentElement.classList.contains("sf-theme-transitioning")).toBe(false);
    });

    Object.defineProperty(window, "innerWidth", { value: origInnerW, configurable: true });
    Object.defineProperty(window, "innerHeight", { value: origInnerH, configurable: true });
  });

  it("auto-logs out stale single-location session when /api/v1/auth/me returns 401 on focus/load", async () => {
    setSessionToken("tok_superseded_1");
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url) => {
        const target = String(url);
        if (target.endsWith("/api/v1/auth/me")) {
          return new Response(
            JSON.stringify({
              error: "invalid_credentials",
              detail: "Session logged out because this account signed in from another location or renewed its token.",
            }),
            { status: 401, headers: { "Content-Type": "application/json" } },
          );
        }
        if (target.endsWith("/api/v1/health")) {
          return new Response(
            JSON.stringify({ status: "ok", api_ready: true, model_ready: true, database: { mode: "postgres", connected: true } }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        if (target.endsWith("/api/v1/datasets")) return new Response(JSON.stringify({ dataset_profiles: [] }), { status: 200, headers: { "Content-Type": "application/json" } });
        if (target.endsWith("/api/v1/presets")) return new Response(JSON.stringify({ corruption_presets: {} }), { status: 200, headers: { "Content-Type": "application/json" } });
        if (target.endsWith("/api/v1/drives")) return new Response(JSON.stringify({ drives: [] }), { status: 200, headers: { "Content-Type": "application/json" } });
        if (target.endsWith("/api/v1/models")) return new Response(JSON.stringify({ models: [] }), { status: 200, headers: { "Content-Type": "application/json" } });
        if (target.startsWith("/api/v1/runs")) return new Response(JSON.stringify({ runs: [] }), { status: 200, headers: { "Content-Type": "application/json" } });
        return new Response(JSON.stringify({}), { status: 200, headers: { "Content-Type": "application/json" } });
      }),
    );

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/overview"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(getSessionToken()).toBe("");
      expect(screen.getByText(/signed in from another location/i)).toBeInTheDocument();
    });
  });

  it("renders Overview outcome-first telemetry primitives and navigation guide", async () => {
    const mockFetch = vi.fn(async (url, init) => {
      const target = String(url);
      const method = init?.method || "GET";
      const jsonOk = (data) =>
        new Response(JSON.stringify(data), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });

      if (target.endsWith("/api/v1/health")) {
        return jsonOk({
          status: "ok",
          api_ready: true,
          model_ready: true,
          model_source: "local",
          deploy_profile: "standard",
          budget: { keep_live_rollback_in_memory: true, replay_shard_lru_max: 64 },
          database: { mode: "postgres", connected: true, target_masked: "postgresql://test_user:***@db.example.com/infera_test" },
          auth: { mode: "local_dev" },
          active_model: { model_ref: "infera-model:v1-dev", calibration_ref: "cal-v1:T=1.0" },
        });
      }
      if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: ["cmht-core3", "cmht-exact6"] });
      if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: { rgb: ["blur"] } });
      if (target.endsWith("/api/v1/drives")) {
        return jsonOk({ drives: [{ drive_id: "drive_dusk_clear_0", sample_count: 6, has_recovery_clip: false }] });
      }
      if (target.endsWith("/api/v1/models")) return jsonOk({ models: [], can_rollback: false });
      if (target.startsWith("/api/v1/samples?")) {
        return jsonOk({
          total: 1,
          samples: [{ sample_id: "drive_dusk_clear_0_test_0000", drive_id: "drive_dusk_clear_0", timestamp: 1700000000 }],
        });
      }
      if (target.includes("/sensor-status")) {
        const st = (s) => ({
          state: "HEALTHY",
          available: true,
          synchrony_grade: "EXACT",
          delta_ms: 4,
          quality: 0.92,
          telemetry_status: "OBSERVED",
          reason: "ok",
        });
        return jsonOk({
          support_tier: "exact_six",
          sensor_status: {
            rgb: st("rgb"),
            thermal: st("thermal"),
            lidar: st("lidar"),
            radar_cmht: st("radar_cmht"),
            imu: st("imu"),
            gps: st("gps"),
          },
        });
      }
      if (target.startsWith("/api/v1/runs")) {
        return jsonOk({
          runs: [
            {
              run_id: "run_persisted_1",
              sample_id: "drive_dusk_clear_0_test_0000",
              decision: "ESTIMATE",
              support_tier: "exact_six",
              uncertainty_score: 0.312,
              latency_ms: 9.4,
            },
          ],
        });
      }
      if (target.includes("/api/v1/inference/") && method === "POST") {
        return jsonOk({
          run_id: "run_live_999",
          sample_id: "drive_dusk_clear_0_test_0000",
          decision: "ESTIMATE",
          support_tier: "exact_six",
          calibration_ref: "cal-v1:T=1.0",
          mode: "accuracy_first",
          uncertainty_score: 0.28,
          latency_ms: 8.1,
          scene_state: {
            Car: {
              count_bucket: "1",
              presence_prob: 0.89,
              bucket_probs: { "0": 0.11, "1": 0.72, "2+": 0.17 },
              status: "INFERRED",
              uncertainty: "LOW",
              sources: ["rgb", "lidar"],
            },
          },
        });
      }
      if (target.includes("/api/v1/provenance/")) {
        return jsonOk({ run_id: "run_live_999", fields: [{ field: "Car", value: "1", status: "INFERRED" }] });
      }
      return jsonOk({});
    });

    vi.stubGlobal("fetch", mockFetch);

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/overview"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByText("ALL REQUESTED")).toBeInTheDocument();
      expect(screen.queryByText("API + DB READY")).toBeNull();
    });
    const toggleEl = screen.getByTestId("theme-toggle-btn");
    expect(toggleEl.parentElement?.lastElementChild).toBe(toggleEl);
    // Sidebar footer no longer renders redundant DB status banner
    expect(screen.queryByText(/^PostgreSQL$/i)).toBeNull();
    expect(screen.queryByText(/SNH-AI-04|SenseFusion/i)).toBeNull();
    expect(screen.getByText("run_persisted_1")).toBeInTheDocument();
    expect(screen.getByText("Scene Verdict")).toBeInTheDocument();
    expect(screen.getByText("AWAITING RUN")).toBeInTheDocument();
    expect(screen.queryByText(/LVL /i)).toBeNull();

    // Contract sidebar into Discord-style icon rail and confirm floating hover tooltip
    const collapseBtn = screen.getByTestId("sidebar-collapse-btn");
    fireEvent.click(collapseBtn);
    await waitFor(() => {
      expect(window.localStorage.getItem("infera_sidebar_collapsed")).toBe("true");
      expect(screen.getByRole("complementary", { name: /INFERA navigation/i })).toHaveAttribute(
        "data-collapsed",
        "true",
      );
    });
    fireEvent.mouseEnter(screen.getByRole("link", { name: /Fault Stress Lab/i }));
    expect(screen.getByTestId("discord-rail-tooltip")).toHaveTextContent(/Fault Stress Lab/i);
    fireEvent.click(collapseBtn);
    expect(window.localStorage.getItem("infera_sidebar_collapsed")).toBe("false");

    const runBtn = screen.getByRole("button", { name: /Run Calibrated Inference/i });
    await waitFor(() => expect(runBtn).toBeEnabled());
    fireEvent.click(runBtn);

    await waitFor(() => {
      expect(screen.getByText(/Calibrated Scene Entropy/i)).toBeInTheDocument();
    });
    expect(screen.getAllByText(/72%/).length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText(/Developer JSON/i)).toBeNull();
    expect(screen.getByRole("link", { name: /Open 6-Stream Monitor/i })).toHaveAttribute("href", "/sensor-monitor");
    expect(screen.getAllByRole("link", { name: /Audit/i })[0]).toHaveAttribute("href", "/provenance");
  });

  it("renders SensorMonitorPage with BEV LiDAR/Radar counts, IMU/GPS waveforms, and frame stepping", async () => {
    const requestedSamples = [];
    const mockFetch = vi.fn(async (url) => {
      const target = String(url);
      const jsonOk = (data) =>
        new Response(JSON.stringify(data), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });

      if (target.endsWith("/api/v1/health")) {
        return jsonOk({
          status: "ok",
          api_ready: true,
          model_ready: true,
          database: { mode: "sqlite", connected: true },
          active_model: { model_ref: "infera-model:v1-dev" },
        });
      }
      if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: ["cmht-core3", "cmht-exact6"] });
      if (target.endsWith("/api/v1/presets")) {
        return jsonOk({
          corruption_presets: {
            rgb: ["blur", "noise", "exposure", "occlusion"],
            thermal: ["contrast_loss", "saturation", "noise"],
          },
        });
      }
      if (target.endsWith("/api/v1/drives")) {
        return jsonOk({ drives: [{ drive_id: "drive_dusk_clear_0", sample_count: 2 }] });
      }
      if (target.endsWith("/api/v1/models")) return jsonOk({ models: [] });
      if (target.startsWith("/api/v1/runs")) return jsonOk({ runs: [] });
      if (target.startsWith("/api/v1/samples?")) {
        return jsonOk({
          total: 2,
          samples: [
            { sample_id: "drive_dusk_clear_0_test_0000", drive_id: "drive_dusk_clear_0" },
            { sample_id: "drive_dusk_clear_0_test_0001", drive_id: "drive_dusk_clear_0" },
          ],
        });
      }
      if (target.includes("/sensor-status")) {
        return jsonOk({ support_tier: "exact_six", sensor_status: {} });
      }
      if (target.includes("/preview/lidar")) {
        return jsonOk({
          total_valid_points: 1842,
          returned_points: 2,
          channels: ["x", "y", "z", "intensity"],
          bounds: { x: [-50, 50], y: [-50, 50] },
          points: [
            [12.4, -3.1, 0.2, 200],
            [18.0, 4.5, 0.8, 150],
          ],
        });
      }
      if (target.includes("/preview/radar_cmht")) {
        return jsonOk({
          total_valid_points: 64,
          returned_points: 1,
          channels: ["x", "y", "z", "vr"],
          bounds: { x: [-50, 50], y: [-50, 50] },
          points: [[14.2, -1.2, 0.1, 1.8]],
        });
      }
      if (target.includes("/preview/imu")) {
        return jsonOk({
          imu: {
            channels: ["ax", "ay", "az", "gx", "gy", "gz"],
            steps: 3,
            series: [
              [0.1, 0.0, 9.8, 0.01, -0.02, 0.0],
              [0.2, 0.1, 9.81, 0.02, -0.01, 0.01],
              [0.15, 0.05, 9.8, 0.01, 0.0, 0.02],
            ],
            accel_std_mean: 0.042,
          },
          gps: {
            channels: ["x", "y", "speed", "heading"],
            vector: [10.0, 2.0, 8.45, 0.5236],
          },
        });
      }
      if (target.includes("/api/v1/samples/drive_dusk_clear_0_test_0000")) {
        requestedSamples.push("0000");
        return jsonOk({
          sample_id: "drive_dusk_clear_0_test_0000",
          previous_sample_id: null,
          next_sample_id: "drive_dusk_clear_0_test_0001",
          split: "test",
          available_streams: ["rgb", "thermal", "lidar", "radar_cmht", "imu", "gps"],
        });
      }
      if (target.includes("/api/v1/samples/drive_dusk_clear_0_test_0001")) {
        requestedSamples.push("0001");
        return jsonOk({
          sample_id: "drive_dusk_clear_0_test_0001",
          previous_sample_id: "drive_dusk_clear_0_test_0000",
          next_sample_id: null,
          split: "test",
          available_streams: ["rgb", "thermal", "lidar", "radar_cmht", "imu", "gps"],
        });
      }
      return jsonOk({});
    });

    vi.stubGlobal("fetch", mockFetch);

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/sensor-monitor"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByText("LiDAR: 2/1842")).toBeInTheDocument();
      expect(screen.getByText("Radar: 1/64")).toBeInTheDocument();
    });
    expect(screen.getByText("0.042")).toBeInTheDocument();
    expect(screen.getByText("8.450")).toBeInTheDocument();
    expect(screen.getByText("Heading: 30°")).toBeInTheDocument();
    expect(screen.getByLabelText("RGB Fault Preview")).toBeInTheDocument();
    expect(screen.getByLabelText("Thermal Fault Preview")).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "Contrast Loss" })).toHaveValue("contrast_loss");
    expect(screen.getByRole("option", { name: "Occlusion" })).toHaveValue("occlusion");

    const prevBtn = screen.getByRole("button", { name: /Previous Frame/i });
    const nextBtn = screen.getByRole("button", { name: /Next Frame/i });
    expect(prevBtn).toBeDisabled();
    expect(nextBtn).toBeEnabled();

    fireEvent.click(nextBtn);
    await waitFor(() => {
      expect(requestedSamples).toContain("0001");
    });
  });

  it("renders ProfilesPage with cmht-core3 vs cmht-exact6 compatibility, caveat banner, and drive matrix", async () => {
    const mockFetch = vi.fn(async (url) => {
      const target = String(url);
      const jsonOk = (data) =>
        new Response(JSON.stringify(data), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });

      if (target.endsWith("/api/v1/health")) {
        return jsonOk({ status: "ok", api_ready: true, model_ready: true, database: { mode: "sqlite", connected: true } });
      }
      if (target.endsWith("/api/v1/datasets")) {
        return jsonOk({
          dataset_profiles: ["cmht-core3", "cmht-exact6"],
          contract_version: "infera-inference-v1",
          preprocess_version: "preprocess-v1",
          calibration_version: "calibration-v1",
          class_names: ["Car", "Pedestrian", "Cyclist"],
          count_buckets: ["0", "1", "2+"],
          label_provenance: "CMHT 2D/3D target counts originate from LiDAR-annotated 3D detections.",
          sensor_schema: { cmht_core: { rgb: [3, 128, 128], lidar: [64, 128, 128] } },
        });
      }
      if (target.endsWith("/api/v1/models/active")) {
        return jsonOk({
          ready: true,
          active_model: {
            model_ref: "infera-model:v1-dev",
            architecture: "ModalityGatedFusionNet",
            dataset_profiles: ["cmht-core3", "cmht-exact6"],
            contract_version: "infera-inference-v1",
          },
        });
      }
      if (target.endsWith("/api/v1/drives")) {
        return jsonOk({
          drives: [
            {
              drive_id: "dusk_clear_0",
              sample_count: 18,
              splits: ["test"],
              exact_six_fraction: 0.83,
              has_recovery_clip: true,
              sensor_coverage: { rgb: 1.0, thermal: 1.0, lidar: 1.0, radar_cmht: 0.83, imu: 1.0, gps: 1.0 },
            },
          ],
        });
      }
      if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: {} });
      if (target.endsWith("/api/v1/models")) return jsonOk({ models: [] });
      if (target.startsWith("/api/v1/samples?")) return jsonOk({ total: 0, samples: [] });
      if (target.startsWith("/api/v1/runs")) return jsonOk({ runs: [] });
      return jsonOk({});
    });

    vi.stubGlobal("fetch", mockFetch);

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/profiles"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Dataset Profiles & Alignment Compatibility/i })).toBeInTheDocument();
    });
    expect(screen.getByRole("heading", { name: "cmht-core3" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "cmht-exact6" })).toBeInTheDocument();
    expect(screen.getByText(/Label & Evaluation Provenance Caveat/i)).toBeInTheDocument();
    expect(screen.getByText("ModalityGatedFusionNet")).toBeInTheDocument();
    expect(screen.getByText("83%")).toBeInTheDocument();
    expect(screen.getByText("cmht_core")).toBeInTheDocument();
  });

  it("renders FailureLabPage with live presets, corruption controls, baseline vs modified diffs, and ABSTAIN trigger", async () => {
    let postedBody = null;
    const mockFetch = vi.fn(async (url, init) => {
      const target = String(url);
      const method = init?.method || "GET";
      const jsonOk = (data) =>
        new Response(JSON.stringify(data), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });

      if (target.endsWith("/api/v1/health")) {
        return jsonOk({
          status: "ok",
          api_ready: true,
          model_ready: true,
          database: { mode: "postgres", connected: true },
          active_model: { model_ref: "infera-model:v1-dev" },
        });
      }
      if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: ["cmht-core3"] });
      if (target.endsWith("/api/v1/presets")) {
        return jsonOk({
          sensor_order: ["rgb", "thermal", "lidar", "radar_cmht", "imu", "gps"],
          corruption_presets: {
            rgb: ["blur", "noise", "occlusion"],
            thermal: ["contrast_loss"],
            lidar: ["point_dropout", "jitter"],
            radar_cmht: ["point_dropout"],
            imu: ["frozen"],
            gps: ["jump"],
          },
          severity_levels: [1, 2, 3],
          quick_masks: {
            all_six: { rgb: true, thermal: true, lidar: true, radar_cmht: true, imu: true, gps: true },
            drop_rgb: { rgb: false, thermal: true, lidar: true, radar_cmht: true, imu: true, gps: true },
            zero_evidence_abstain: { rgb: false, thermal: false, lidar: false, radar_cmht: false, imu: false, gps: false },
          },
        });
      }
      if (target.endsWith("/api/v1/drives")) {
        return jsonOk({ drives: [{ drive_id: "drive_dusk_clear_0", sample_count: 1 }] });
      }
      if (target.endsWith("/api/v1/models")) return jsonOk({ models: [] });
      if (target.startsWith("/api/v1/runs")) return jsonOk({ runs: [] });
      if (target.startsWith("/api/v1/samples?")) {
        return jsonOk({
          total: 1,
          samples: [{ sample_id: "drive_dusk_clear_0_test_0000", drive_id: "drive_dusk_clear_0" }],
        });
      }
      if (target.includes("/sensor-status")) {
        const ok = { state: "HEALTHY", available: true, synchrony_grade: "EXACT", telemetry_status: "OBSERVED" };
        return jsonOk({
          support_tier: "exact_six",
          sensor_status: { rgb: ok, thermal: ok, lidar: ok, radar_cmht: ok, imu: ok, gps: ok },
        });
      }
      if (target.includes("/api/v1/inference/") && method === "POST") {
        postedBody = JSON.parse(init.body);
        return jsonOk({
          run_id: "run_lab_cmp_1",
          sample_id: "drive_dusk_clear_0_test_0000",
          decision: "ABSTAIN",
          abstain_reason: "Calibrated scene uncertainty (0.941) exceeded threshold (0.920).",
          support_tier: "partial_core",
          uncertainty_score: 0.941,
          ground_truth: { Car: 1 },
          class_names: ["Car"],
          sensor_status: {
            rgb: { state: "MISSING", available: false, telemetry_status: "UNAVAILABLE", gate_weight: 0.0 },
            thermal: { state: "HEALTHY", available: true, telemetry_status: "OBSERVED", gate_weight: 0.45 },
            lidar: { state: "DEGRADED", available: true, telemetry_status: "OBSERVED", gate_weight: 0.55 },
            radar_cmht: { state: "HEALTHY", available: true, telemetry_status: "OBSERVED", gate_weight: 0.0 },
            imu: { state: "HEALTHY", available: true, telemetry_status: "OBSERVED", gate_weight: 0.0 },
            gps: { state: "HEALTHY", available: true, telemetry_status: "OBSERVED", gate_weight: 0.0 },
          },
          scene_state: {
            Car: {
              count_bucket: "ABSTAINED",
              presence_prob: null,
              bucket_probs: { "0": 0.34, "1": 0.33, "2+": 0.33 },
              status: "ABSTAINED",
            },
          },
          baseline: {
            decision: "ESTIMATE",
            support_tier: "exact_six",
            uncertainty_score: 0.24,
            sensor_status: {
              rgb: { state: "HEALTHY", available: true, telemetry_status: "OBSERVED", gate_weight: 0.35 },
              thermal: { state: "HEALTHY", available: true, telemetry_status: "OBSERVED", gate_weight: 0.25 },
              lidar: { state: "HEALTHY", available: true, telemetry_status: "OBSERVED", gate_weight: 0.40 },
              radar_cmht: { state: "HEALTHY", available: true, telemetry_status: "OBSERVED", gate_weight: 0.0 },
              imu: { state: "HEALTHY", available: true, telemetry_status: "OBSERVED", gate_weight: 0.0 },
              gps: { state: "HEALTHY", available: true, telemetry_status: "OBSERVED", gate_weight: 0.0 },
            },
            scene_state: {
              Car: {
                count_bucket: "1",
                presence_prob: 0.88,
                bucket_probs: { "0": 0.12, "1": 0.72, "2+": 0.16 },
                status: "INFERRED",
              },
            },
          },
        });
      }
      if (target.includes("/api/v1/provenance/")) {
        return jsonOk({ run_id: "run_lab_cmp_1", fields: [] });
      }
      return jsonOk({});
    });

    vi.stubGlobal("fetch", mockFetch);

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/failure-lab"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Failure Laboratory/i })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Drop RGB" }));
    fireEvent.change(screen.getByLabelText("Corruption", { selector: "#corr-type-lidar" }), {
      target: { value: "jitter" },
    });

    const compareBtn = screen.getByRole("button", { name: /Run Baseline \+ Modified Inference/i });
    await waitFor(() => expect(compareBtn).toBeEnabled());
    fireEvent.click(compareBtn);

    await waitFor(() => {
      expect(screen.getByText(/ESTIMATE → ABSTAIN Triggered/i)).toBeInTheDocument();
    });

    expect(postedBody.compare_baseline).toBe(true);
    expect(postedBody.requested_availability_mask.rgb).toBe(false);
    expect(postedBody.corruption_preset.lidar).toEqual({ type: "jitter", severity: 2 });
    expect(screen.getByText(/Δ -0\.35/)).toBeInTheDocument();
    expect(screen.getByText(/Δ \+0\.20/)).toBeInTheDocument();
    expect(screen.getByText("Ref: 1")).toBeInTheDocument();
    expect(screen.getByText(/View Provenance \(run_lab_cmp_1\)/i)).toBeInTheDocument();
  });

  it("renders ProvenancePage ledger table, solid vs dashed boundary links, and detail bucket breakdown", async () => {
    const mockFetch = vi.fn(async (url) => {
      const target = String(url);
      const jsonOk = (data) =>
        new Response(JSON.stringify(data), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });

      if (target.endsWith("/api/v1/health")) {
        return jsonOk({ status: "ok", api_ready: true, model_ready: true, database: { mode: "postgres", connected: true } });
      }
      if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: ["cmht-core3"] });
      if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: {} });
      if (target.endsWith("/api/v1/drives")) return jsonOk({ drives: [] });
      if (target.endsWith("/api/v1/models")) return jsonOk({ models: [] });
      if (target.startsWith("/api/v1/samples?")) return jsonOk({ total: 0, samples: [] });
      if (target.startsWith("/api/v1/runs")) {
        return jsonOk({
          runs: [
            {
              run_id: "run_prov_1",
              sample_id: "drive_dusk_clear_0_test_0000",
              decision: "ESTIMATE",
            },
          ],
        });
      }
      if (target.includes("/api/v1/provenance/run_prov_1")) {
        return jsonOk({
          run_id: "run_prov_1",
          sample_id: "drive_dusk_clear_0_test_0000",
          model_ref: "infera-model:v1-dev",
          decision: "ESTIMATE",
          uncertainty_score: 0.28,
          abstain_reason: null,
          support_tier: "full_core",
          sensor_status: {
            rgb: { state: "HEALTHY", telemetry_status: "OBSERVED", delta_ms: 4.0, gate_weight: 0.42, quality: 0.94 },
            thermal: { state: "HEALTHY", telemetry_status: "OBSERVED", delta_ms: 6.0, gate_weight: 0.28, quality: 0.90 },
            lidar: { state: "HEALTHY", telemetry_status: "OBSERVED", delta_ms: 2.0, gate_weight: 0.30, quality: 0.95 },
            radar_cmht: { state: "MISSING", telemetry_status: "UNAVAILABLE", delta_ms: null, gate_weight: 0.0, quality: 0.0 },
            imu: { state: "STALE", telemetry_status: "STALE", delta_ms: 190.0, gate_weight: 0.0, quality: 0.25 },
            gps: { state: "MISSING", telemetry_status: "UNAVAILABLE", delta_ms: null, gate_weight: 0.0, quality: 0.0 },
          },
          fields: [
            {
              field: "Car",
              value: "2+",
              presence_prob: 0.91,
              bucket_probs: { "0": 0.09, "1": 0.21, "2+": 0.70 },
              status: "INFERRED",
              uncertainty: "LOW",
              uncertainty_score: 0.28,
              sources: ["rgb", "lidar"],
            },
            {
              field: "Pedestrian",
              value: "ABSTAINED",
              presence_prob: null,
              bucket_probs: { "0": 0.34, "1": 0.33, "2+": 0.33 },
              status: "ABSTAINED",
              uncertainty: "HIGH",
              uncertainty_score: 0.96,
              sources: [],
            },
          ],
        });
      }
      return jsonOk({});
    });

    vi.stubGlobal("fetch", mockFetch);

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/provenance"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Evidence Ledger \(2 Class Fields\)/i })).toBeInTheDocument();
    });
    expect(screen.getByText("SOLID = OBSERVED · DASHED = INFERRED · BROKEN = ABSTAINED / UNAVAILABLE")).toBeInTheDocument();
    expect(screen.getByText("H = 0.2800")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Car" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Car — Bucket 2\+/i })).toBeInTheDocument();
    });
    expect(screen.getByText("70%")).toBeInTheDocument();
  });

  it("attaches X-Admin-Token only on admin actions and builds preview/recovery/eval calls cleanly", async () => {
    setAdminToken("ops-secret-token");
    const calls = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url, init) => {
        calls.push({ url: String(url), headers: init?.headers });
        return new Response(JSON.stringify({ ok: true }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }),
    );

    expect(getSamplePreviewUrl("s1", "rgb", { corruptionType: "blur", severity: 3 })).toContain(
      "/api/v1/samples/s1/preview/rgb?corruption_type=blur&severity=3",
    );

    await fetchEvaluation();
    await simulateRecovery({ faulty_sensor: "rgb" });
    await activateModel({ reference: "production" });

    expect(calls[0].headers.get("X-Admin-Token")).toBeNull();
    expect(calls[1].headers.get("X-Admin-Token")).toBeNull();
    expect(calls[2].headers.get("X-Admin-Token")).toBe("ops-secret-token");
  });

  it("renders offline alert banner cleanly on /overview when backend is unreachable", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new TypeError("Failed to fetch");
      }),
    );

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/overview"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/could not be reached/i);
    });
    expect(screen.queryByText(/^offline$/i)).toBeNull();
  });

  it("renders RecoveryPage with simulation playback, SVG curve, and step stepping", async () => {
    let simBody = null;
    const mockFetch = vi.fn(async (url, init) => {
      const target = String(url);
      const method = init?.method || "GET";
      const jsonOk = (data) =>
        new Response(JSON.stringify(data), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });

      if (target.endsWith("/api/v1/health")) {
        return jsonOk({
          status: "ok",
          api_ready: true,
          model_ready: true,
          budget: { max_recovery_steps: 10 },
          database: { mode: "sqlite", connected: true },
        });
      }
      if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: [] });
      if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: {} });
      if (target.endsWith("/api/v1/drives")) {
        return jsonOk({ drives: [{ drive_id: "drive_night_rain_2", sample_count: 12, has_recovery_clip: true }] });
      }
      if (target.endsWith("/api/v1/models")) return jsonOk({ models: [] });
      if (target.startsWith("/api/v1/runs")) return jsonOk({ runs: [] });
      if (target.startsWith("/api/v1/samples?")) return jsonOk({ total: 0, samples: [] });
      if (target.endsWith("/api/v1/recovery/simulate") && method === "POST") {
        simBody = JSON.parse(init.body);
        return jsonOk({
          sim_id: "sim_test_42",
          clip_drive_id: "drive_night_rain_2",
          faulty_sensor: "rgb",
          fault_mode: "MISSING",
          outage_start: 1,
          outage_end: 2,
          recovery_valid_samples_K: 4,
          recovered_steps: 2,
          total_latency_ms: 14.2,
          steps: [
            {
              step_index: 0,
              sample_id: "frame_0",
              in_outage: false,
              faulty_sensor_state: "HEALTHY",
              faulty_sensor_quality: 0.91,
              faulty_sensor_gate_weight: 0.38,
              decision: "ESTIMATE",
              support_tier: "full_core",
              uncertainty_score: 0.24,
              latency_ms: 4.1,
              scene_state: { Car: { count_bucket: "1", presence_prob: 0.85, status: "INFERRED" } },
              sensor_states: { rgb: { state: "HEALTHY", gate_weight: 0.38 } },
            },
            {
              step_index: 1,
              sample_id: "frame_1",
              in_outage: true,
              faulty_sensor_state: "MISSING",
              faulty_sensor_quality: 0.0,
              faulty_sensor_gate_weight: 0.0,
              decision: "ESTIMATE",
              support_tier: "partial_core",
              uncertainty_score: 0.52,
              latency_ms: 4.5,
              scene_state: { Car: { count_bucket: "1", presence_prob: 0.72, status: "INFERRED" } },
              sensor_states: { rgb: { state: "MISSING", gate_weight: 0.0 } },
            },
            {
              step_index: 2,
              sample_id: "frame_2",
              in_outage: false,
              faulty_sensor_state: "RECOVERING",
              faulty_sensor_quality: 0.22,
              faulty_sensor_gate_weight: 0.14,
              decision: "ESTIMATE",
              support_tier: "full_core",
              uncertainty_score: 0.39,
              latency_ms: 4.3,
              scene_state: { Car: { count_bucket: "1", presence_prob: 0.81, status: "INFERRED" } },
              sensor_states: { rgb: { state: "RECOVERING", gate_weight: 0.14 } },
            },
          ],
        });
      }
      return jsonOk({});
    });

    vi.stubGlobal("fetch", mockFetch);

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/recovery"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Recovery Timeline/i })).toBeInTheDocument();
    });

    const simBtn = screen.getByRole("button", { name: /Simulate Recovery Clip/i });
    await waitFor(() => expect(simBtn).toBeEnabled());
    fireEvent.click(simBtn);

    await waitFor(() => {
      expect(screen.getByText(/Sim: sim_test_42/i)).toBeInTheDocument();
    });

    expect(simBody.faulty_sensor).toBe("rgb");
    expect(screen.getByRole("tab", { name: /t=1.*MISSING/i })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: /t=2.*RECOVERING/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("tab", { name: /t=2.*RECOVERING/i }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Active Frame t=2 · frame_2/i })).toBeInTheDocument();
    });
  });

  it("renders EvaluationPage with calibration, risk-coverage curve, counterfactual utility, and slice filter", async () => {
    const mockFetch = vi.fn(async (url) => {
      const target = String(url);
      const jsonOk = (data) =>
        new Response(JSON.stringify(data), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });

      if (target.endsWith("/api/v1/health")) {
        return jsonOk({ status: "ok", api_ready: true, model_ready: true, database: { mode: "sqlite", connected: true } });
      }
      if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: [] });
      if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: {} });
      if (target.endsWith("/api/v1/drives")) return jsonOk({ drives: [] });
      if (target.endsWith("/api/v1/models")) return jsonOk({ models: [] });
      if (target.startsWith("/api/v1/runs")) return jsonOk({ runs: [] });
      if (target.startsWith("/api/v1/samples?")) return jsonOk({ total: 0, samples: [] });
      if (target.endsWith("/api/v1/evaluation")) {
        return jsonOk({
          eval_scope_note: "Evaluated with strict Core-3 and within-drive Exact-6 separation.",
          metrics: {
            n_samples: 12,
            macro_f1_supported_classes: 0.76,
            mean_bucket_acc: 0.84,
            ece: 0.08,
            nll: 0.65,
            brier: 0.31,
            coverage: 0.92,
            abstain_rate: 0.08,
            selective_macro_f1_on_estimate: 0.81,
          },
          exact6_metrics: { macro_f1_supported_classes: 0.83, within_drive_warning: "Within-drive dusk_clear_0 subset." },
          calibration: {
            method: "temperature_scaling",
            temperature: 1.24,
            abstain_uncertainty_threshold: 0.9,
            uncalibrated_calib: { ece: 0.19, nll: 0.82, brier: 0.41 },
            calibrated_calib: { ece: 0.08, nll: 0.65, brier: 0.31 },
            risk_coverage_curve: [
              { uncertainty_threshold: 0.75, coverage: 0.82, selective_bucket_acc: 0.89 },
              { uncertainty_threshold: 0.92, coverage: 0.95, selective_bucket_acc: 0.84 },
            ],
            group_metrics: {
              all_core: { n_samples: 12, ece: 0.08, macro_f1_supported: 0.78 },
              exact_six: { status: "NO_ELIGIBLE_SUPPORT", n_samples: 0 },
            },
          },
          stress_tests: {
            sensor_health_eval: { precision: 0.97, recall: 0.94, false_alarm_rate: 0.02, measured_time_to_recover_steps: 4 },
            validation_stress_tests: { zero_evidence_abstain_rate: 1.0 },
            counterfactual_utility: {
              modalities: {
                rgb: { status: "EVALUATED", n_eligible_eval_samples: 12, mean_delta_nll: 0.092, val_macro_f1_with: 0.76, val_macro_f1_without: 0.61, helpful_fraction: 0.83 },
                radar_cmht: { status: "SKIPPED_NO_ELIGIBLE_SUPPORT", n_eligible_eval_samples: 0 },
              },
            },
          },
          slices: {
            per_drive_metrics: [
              { drive_id: "dusk_clear_0", n_samples: 6, macro_f1_supported: 0.83, mean_bucket_acc: 0.87, ece: 0.06 },
              { drive_id: "night_rain_2", n_samples: 12, macro_f1_supported: 0.71, mean_bucket_acc: 0.80, ece: 0.09 },
            ],
            per_mask_metrics: [
              { mask_name: "all_core", support_tier: "full_core", n_samples: 18, macro_f1: 0.78, abstain_rate: 0.04 },
            ],
          },
        });
      }
      return jsonOk({});
    });

    vi.stubGlobal("fetch", mockFetch);

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/evaluation"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Evaluation, Calibration & Slice Benchmarks/i })).toBeInTheDocument();
    });
    expect(screen.getByText("0.760")).toBeInTheDocument();
    expect(screen.getByText("SKIPPED_NO_ELIGIBLE_SUPPORT")).toBeInTheDocument();
    expect(screen.getByText("night_rain_2")).toBeInTheDocument();
    expect(screen.getByText(/zero evidence abstain rate/i)).toBeInTheDocument();

    fireEvent.change(screen.getByLabelText("Filter evaluation slices"), { target: { value: "dusk" } });
    expect(screen.getByText("dusk_clear_0")).toBeInTheDocument();
    expect(screen.queryByText("night_rain_2")).not.toBeInTheDocument();
  });

  it("renders ModelManagerPage with session token drawer, activation, rollback, and unauthorized rejection", async () => {
    const mockFetch = vi.fn(async (url, init) => {
      const target = String(url);
      const method = init?.method || "GET";
      const jsonRes = (data, status = 200) =>
        new Response(JSON.stringify(data), {
          status,
          headers: { "Content-Type": "application/json" },
        });

      if (target.endsWith("/api/v1/health")) {
        return jsonRes({
          status: "ok",
          api_ready: true,
          model_ready: true,
          auth: { mode: "token", admin_token_configured: true },
          permissions: { requires_admin_token: true },
          wandb: { artifact_name: "infera-model", allowed_refs: ["production", "candidate"] },
          active_model: { model_ref: "infera-model:candidate", artifact_name: "infera-model" },
        });
      }
      if (target.endsWith("/api/v1/datasets")) return jsonRes({ dataset_profiles: [] });
      if (target.endsWith("/api/v1/presets")) return jsonRes({ corruption_presets: {} });
      if (target.endsWith("/api/v1/drives")) return jsonRes({ drives: [] });
      if (target.startsWith("/api/v1/runs")) return jsonRes({ runs: [] });
      if (target.startsWith("/api/v1/samples?")) return jsonRes({ total: 0, samples: [] });
      if (target.endsWith("/api/v1/models")) {
        return jsonRes({
          model_source: "local",
          can_rollback: true,
          rollback_mode: "in_memory",
          active_model: { model_ref: "infera-model:candidate", artifact_name: "infera-model" },
          models: [
            { artifact_name: "infera-model", reference: "candidate", version: "v1", source_kind: "local", active: true },
            { artifact_name: "infera-model", reference: "production", version: "v2", source_kind: "local", active: false },
          ],
        });
      }
      if (target.endsWith("/api/v1/models/active")) {
        return jsonRes({
          ready: true,
          model_source: "local",
          active_model: { model_ref: "infera-model:candidate", calibration_ref: "cal-v1", contract_version: "infera-inference-v1" },
        });
      }
      if (target.startsWith("/api/v1/models/audit")) {
        return jsonRes({
          events: [{ action: "ACTIVATE", reference: "candidate", actor: "startup", status: "ACTIVATED", source_kind: "local", detail: "Loaded ok" }],
        });
      }
      if (target.endsWith("/api/v1/admin/models/activate") && method === "POST") {
        const tok = init?.headers?.get("X-Admin-Token");
        if (tok !== "valid-ops-token") {
          return jsonRes({ error: "unauthorized", detail: "Missing or invalid admin token." }, 401);
        }
        return jsonRes({ status: "activated", active_model: { model_ref: "infera-model:production" } });
      }
      if (target.endsWith("/api/v1/admin/models/rollback") && method === "POST") {
        return jsonRes({ status: "rolled_back", active_model: { model_ref: "infera-model:candidate" } });
      }
      return jsonRes({});
    });

    vi.stubGlobal("fetch", mockFetch);

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/models"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /Model Registry & Version Manager/i })).toBeInTheDocument();
    });

    // Without token -> unauthorized 401 surfaced cleanly
    const activateProdBtn = screen.getByRole("button", { name: "Activate" });
    fireEvent.click(activateProdBtn);
    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(/HTTP 401.*Missing or invalid admin token/i);
    });

    // Save session token -> authorized activation + rollback succeed cleanly
    fireEvent.change(screen.getByLabelText("Runtime Admin Token"), { target: { value: "valid-ops-token" } });
    fireEvent.click(screen.getByRole("button", { name: "Save Token" }));

    fireEvent.click(screen.getByRole("button", { name: "Activate" }));
    await waitFor(() => {
      expect(screen.getByText(/Activate production succeeded/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Rollback Previous/i }));
    await waitFor(() => {
      expect(screen.getByText(/Rollback Model succeeded/i)).toBeInTheDocument();
    });
  });

  it("renders DiagnosticsPage with sanitized DB/W&B state, deploy budget, and audit table", async () => {
    const mockFetch = vi.fn(async (url) => {
      const target = String(url);
      const jsonOk = (data) =>
        new Response(JSON.stringify(data), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });

      if (target.endsWith("/api/v1/health")) {
        return jsonOk({
          status: "ok",
          api_ready: true,
          model_ready: true,
          replay_available: true,
          deploy_profile: "render_free",
          model_source: "local_fallback",
          budget: { keep_live_rollback_in_memory: false, replay_shard_lru_max: 8, preview_lru_max: 16, torch_num_threads: 1, max_recovery_steps: 10, run_retention_limit: 100 },
          database: { dialect: "postgresql", mode: "postgres", connected: true, target_masked: "postgresql://u:***@db.host/neondb", fallback_to_sqlite: true, pool_pre_ping: true },
          wandb: { enabled: true, project: "infera", artifact_name: "infera-model", configured_ref: "production", api_key_configured: true, allow_latest: false, fallback_enabled: true },
          auth: { mode: "token", admin_token_configured: true, rate_limit_per_min: 30 },
          active_model: { model_ref: "infera-model:v1", calibration_ref: "cal-v1", contract_version: "infera-inference-v1" },
        });
      }
      if (target.startsWith("/api/v1/models/audit")) {
        return jsonOk({
          events: [{ action: "STARTUP_DEGRADED", reference: "production", actor: "system", status: "ACTIVATED", detail: "Fallback active" }],
        });
      }
      if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: [] });
      if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: {} });
      if (target.endsWith("/api/v1/drives")) return jsonOk({ drives: [] });
      if (target.endsWith("/api/v1/models")) return jsonOk({ models: [] });
      if (target.startsWith("/api/v1/runs")) return jsonOk({ runs: [] });
      if (target.startsWith("/api/v1/samples?")) return jsonOk({ total: 0, samples: [] });
      return jsonOk({});
    });

    vi.stubGlobal("fetch", mockFetch);

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/diagnostics"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: /System Diagnostics & Runtime Audit/i })).toBeInTheDocument();
    });
    expect(screen.getByText("RENDER_FREE")).toBeInTheDocument();
    expect(screen.getByText(/Lazy Disk Reload/i)).toBeInTheDocument();
    expect(screen.getByText(/API Key Configured: true/i)).toBeInTheDocument();
    expect(screen.getByText("Fallback active")).toBeInTheDocument();
  });

  it("supports Champion vs Challenger comparison, Policy Tuner, Subset BOM Frontier, and Export Audit Packet", async () => {
    const origCreateObjectURL = URL.createObjectURL;
    const origRevokeObjectURL = URL.revokeObjectURL;
    const createObjectUrlSpy = vi.fn(() => "blob:infera-audit");
    const revokeObjectUrlSpy = vi.fn();
    URL.createObjectURL = createObjectUrlSpy;
    URL.revokeObjectURL = revokeObjectUrlSpy;

    const mockFetch = vi.fn(async (url, init) => {
      const target = String(url);
      const method = init?.method || "GET";
      const jsonOk = (data) =>
        new Response(JSON.stringify(data), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });

      if (target.endsWith("/api/v1/health")) {
        return jsonOk({
          status: "ok",
          api_ready: true,
          model_ready: true,
          wandb: { allowed_refs: ["production", "candidate"] },
          auth: { mode: "local_dev" },
          active_model: { artifact_name: "infera-model", model_ref: "infera-model:production" },
        });
      }
      if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: [] });
      if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: {} });
      if (target.endsWith("/api/v1/drives")) return jsonOk({ drives: [{ drive_id: "d1", sample_count: 2 }] });
      if (target.startsWith("/api/v1/samples?")) return jsonOk({ samples: [{ sample_id: "s1" }] });
      if (target.endsWith("/api/v1/samples/s1/sensor-status")) return jsonOk({ sensor_status: {} });
      if (target.endsWith("/api/v1/models")) return jsonOk({ models: [], can_rollback: false });
      if (target.endsWith("/api/v1/models/active")) {
        return jsonOk({ ready: true, model_source: "local", active_model: { artifact_name: "infera-model", model_ref: "infera-model:production" } });
      }
      if (target.startsWith("/api/v1/models/audit")) return jsonOk({ events: [] });
      if (target.endsWith("/api/v1/models/compare") && method === "POST") {
        return jsonOk({
          sample_id: "s1",
          active: { model_ref: "infera-model:production", decision: "ESTIMATE", uncertainty_score: 0.31, latency_ms: 14.2 },
          challenger: { model_ref: "infera-model:candidate", decision: "ESTIMATE", uncertainty_score: 0.25, latency_ms: 12.8 },
          deltas: {
            uncertainty_delta: -0.06,
            latency_delta_ms: -1.4,
            decision_changed: false,
            gate_deltas: { rgb: 0.05, thermal: -0.02, lidar: -0.03, radar_cmht: 0, imu: 0, gps: 0 },
          },
        });
      }
      if (target.endsWith("/api/v1/evaluation")) {
        return jsonOk({
          metrics: { macro_f1_supported_classes: 0.74, coverage: 0.92, abstain_rate: 0.08 },
          calibration: {
            risk_coverage_curve: [
              { uncertainty_threshold: 0.65, coverage: 0.78, selective_bucket_acc: 0.91 },
              { uncertainty_threshold: 0.92, coverage: 0.95, selective_bucket_acc: 0.81 },
            ],
          },
          subset_frontier: {
            subsets: [
              { mask_name: "exact_six", mask_bits: "111111", candidate_masks: ["111111"], bom_mode: "exact", macro_f1: 0.81, abstain_rate: 0.02 },
              { mask_name: "core3_only", mask_bits: "111000", candidate_masks: ["111000"], bom_mode: "exact", macro_f1: 0.71, abstain_rate: 0.06 },
              { mask_name: "one_core_missing", mask_bits: "", candidate_masks: ["011000", "101000", "110000"], bom_mode: "range", macro_f1: 0.69, abstain_rate: 0.12 },
            ],
          },
          default_policy_preview: { threshold: 0.92, coverage: 0.95, abstain_rate: 0.05, selective_bucket_acc: 0.81, risk_profile_label: "Permissive", note: "Held-out slice" },
        });
      }
      if (target.endsWith("/api/v1/evaluation/policy-preview") && method === "POST") {
        return jsonOk({ threshold: 0.65, coverage: 0.78, abstain_rate: 0.22, selective_bucket_acc: 0.91, risk_profile_label: "Conservative", note: "Held-out slice" });
      }
      return jsonOk({});
    });

    vi.stubGlobal("fetch", mockFetch);

    const modelsRouter = createMemoryRouter(routesConfig, { initialEntries: ["/models"] });
    const { unmount } = render(<App router={modelsRouter} />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Compare vs Active/i })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: /Compare vs Active/i }));
    await waitFor(() => {
      expect(screen.getByText(/MATCHED/i)).toBeInTheDocument();
    });
    unmount();

    const evalRouter = createMemoryRouter(routesConfig, { initialEntries: ["/evaluation"] });
    render(<App router={evalRouter} />);
    await waitFor(() => {
      expect(screen.getByText(/Modality Subset Frontier & Scenario BOM/i)).toBeInTheDocument();
    });
    expect(screen.getByText("core3_only")).toBeInTheDocument();
    expect(screen.getByText("$3,685")).toBeInTheDocument();
    expect(screen.getByText("$770–$3,050")).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText(/LiDAR scenario cost/i), { target: { value: "3000" } });
    await waitFor(() => {
      expect(screen.getByText("$4,285")).toBeInTheDocument();
    });
    fireEvent.change(screen.getByLabelText(/Threshold/i), { target: { value: "0.65" } });
    await waitFor(() => {
      expect(screen.getByText("78%")).toBeInTheDocument();
    });

    URL.createObjectURL = origCreateObjectURL;
    URL.revokeObjectURL = origRevokeObjectURL;
  });

  it("renders AI Situation Summary, Reconstruction Evidence, 4-state Revalidated workflow, and PDF download", async () => {
    const requestedUrls = [];
    const origCreateObjectURL = URL.createObjectURL;
    const origRevokeObjectURL = URL.revokeObjectURL;
    URL.createObjectURL = vi.fn(() => "blob:mock-pdf");
    URL.revokeObjectURL = vi.fn();

    const okSensor = { state: "HEALTHY", available: true, synchrony_grade: "EXACT", delta_ms: 4.0, quality: 1.0, telemetry_status: "OBSERVED", information_state: "OBSERVED", gate_weight: 0.25 };
    const mockFetch = vi.fn(async (url, init) => {
      const target = String(url);
      requestedUrls.push(target);
      const jsonOk = (data) => new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });

      if (target.endsWith("/api/v1/health")) {
        return jsonOk({ status: "ok", api_ready: true, model_ready: true, model_source: "local", deploy_profile: "standard", database: { mode: "sqlite", connected: true }, auth: { mode: "local_dev" }, active_model: { model_ref: "infera-model:v1-dev", calibration_ref: "cal-v1" } });
      }
      if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: ["cmht-core3"] });
      if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: { rgb: ["blur"] } });
      if (target.endsWith("/api/v1/drives")) return jsonOk({ drives: [{ drive_id: "drive_dusk_clear_0", sample_count: 6 }] });
      if (target.endsWith("/api/v1/models")) return jsonOk({ models: [] });
      if (target.endsWith("/api/v1/runs?limit=15")) return jsonOk({ runs: [] });
      if (target.startsWith("/api/v1/samples?")) return jsonOk({ total: 1, samples: [{ sample_id: "drive_dusk_clear_0_test_0000" }] });
      if (target.includes("/sensor-status")) {
        return jsonOk({ support_tier: "exact_six", sensor_status: { rgb: okSensor, thermal: okSensor, lidar: okSensor, radar_cmht: okSensor, imu: okSensor, gps: okSensor } });
      }
      if (target.includes("/api/v1/inference/") && init?.method === "POST") {
        const body = JSON.parse(init.body || "{}");
        const isRgbOff = Boolean(body?.failure_mask?.rgb);
        if (isRgbOff) {
          return jsonOk({
            run_id: "run_recon_1",
            sample_id: "drive_dusk_clear_0_test_0000",
            decision: "ESTIMATE",
            support_tier: "partial_core",
            uncertainty_score: 0.42,
            latency_ms: 8.5,
            sensor_status: { rgb: { state: "MISSING", available: false, quality: 0, gate_weight: 0, telemetry_status: "UNAVAILABLE", information_state: "INFERRED" }, thermal: okSensor, lidar: okSensor, radar_cmht: okSensor, imu: okSensor, gps: okSensor },
            scene_state: { Car: { count_bucket: "1", presence_prob: 0.88, status: "INFERRED", information_state: "INFERRED", bucket_probs: { 0: 0.12, 1: 0.78, "2+": 0.1 }, sources: ["thermal", "lidar"] } },
            reconstruction: {
              has_reconstruction: true,
              history_frames_available: 1,
              reconstructed_modalities: {
                rgb: {
                  sensor_id: "rgb",
                  sensor_label: "RGB Camera",
                  failure_state: "MISSING",
                  information_state: "INFERRED",
                  reconstructable: true,
                  what_was_lost: "Visual textures and lane markings",
                  why_inferred: "Reconstructed from Thermal IR (52%) + LiDAR 3D (48%)",
                  contributor_weights: { thermal: 0.52, lidar: 0.48 },
                  historical_context: { used: true, frames_ago: 1, weight: 0.18 },
                  reconstructed_representation: { quad_labels: ["NW", "NE", "SW", "SE"], spatial_map_2x2: [0.8, 0.5, 0.4, 0.3], range_labels: ["Near", "Mid", "Far"], range_profile_3: [0.5, 0.35, 0.15], activity_scalar: 0.65, presence_prior: 0.88 },
                  reconstruction_confidence: 0.79,
                  limitations: "Exact surface colors cannot be observed without RGB.",
                },
              },
            },
            revalidation: { has_revalidation: false, sensors: {} },
            situation_summary: {
              overall_information_state: "INFERRED",
              headline: "RGB Camera Impaired — Scene Understood via Reconstructed Evidence",
              environmental_situation: "RGB Camera disconnected; surviving streams indicate Car in bucket 1.",
              sensor_availability_narrative: "5 operational, RGB unavailable.",
              lost_information: "Color contrast and lane markings.",
              ai_reconstruction_narrative: "Reconstructed from Thermal + LiDAR + History.",
              confidence_and_uncertainty_narrative: "79% certainty.",
              recovery_revalidation_narrative: "Will revalidate on RGB return.",
              confidence_pct: 58,
            },
          });
        }
        return jsonOk({
          run_id: "run_reval_2",
          sample_id: "drive_dusk_clear_0_test_0000",
          decision: "ESTIMATE",
          support_tier: "exact_six",
          uncertainty_score: 0.31,
          latency_ms: 6.2,
          sensor_status: { rgb: { ...okSensor, information_state: "REVALIDATED" }, thermal: okSensor, lidar: okSensor, radar_cmht: okSensor, imu: okSensor, gps: okSensor },
          scene_state: { Car: { count_bucket: "1", presence_prob: 0.91, status: "INFERRED", information_state: "REVALIDATED", bucket_probs: { 0: 0.09, 1: 0.82, "2+": 0.09 }, sources: ["rgb", "thermal", "lidar"] } },
          reconstruction: { has_reconstruction: false, reconstructed_modalities: {} },
          revalidation: {
            has_revalidation: true,
            sensors: {
              rgb: {
                sensor_id: "rgb",
                sensor_label: "RGB Camera",
                information_state: "REVALIDATED",
                pattern_agreement: 0.86,
                reconstruction_mae: 0.091,
                recalibration_gain: 0.93,
                presence_delta: 0.03,
                prior_reconstructed: { spatial_map_2x2: [0.8, 0.5, 0.4, 0.3] },
                newly_observed: { spatial_map_2x2: [0.82, 0.48, 0.42, 0.31] },
                summary: "RGB Camera restored and revalidated at 86% pattern agreement.",
              },
            },
          },
          situation_summary: {
            overall_information_state: "REVALIDATED",
            headline: "RGB Camera Restored & Revalidated Against Prior Reconstruction",
            environmental_situation: "All restored inputs match physical observation.",
            sensor_availability_narrative: "All 6 sensors operational.",
            lost_information: "None.",
            ai_reconstruction_narrative: "Verified prior proxy on re-entry.",
            confidence_and_uncertainty_narrative: "69% calibrated confidence.",
            recovery_revalidation_narrative: "86% agreement, 0.091 MAE.",
            confidence_pct: 69,
          },
        });
      }
      if (target.includes("/api/v1/report/pdf")) {
        return new Response("%PDF-1.4\n%", { status: 200, headers: { "Content-Type": "application/pdf" } });
      }
      return jsonOk({});
    });

    vi.stubGlobal("fetch", mockFetch);
    const router = createMemoryRouter(routesConfig, { initialEntries: ["/overview"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /2\. Disconnect Camera \(RGB\)/i })).toBeEnabled();
    });

    fireEvent.click(screen.getByRole("button", { name: /2\. Disconnect Camera \(RGB\)/i }));
    await waitFor(() => {
      expect(screen.getByText(/RGB Camera Impaired — Scene Understood via Reconstructed Evidence/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Reconstructed 2×2 Spatial Activity/i)).toBeInTheDocument();
    expect(screen.getByText(/History t-1 \(18%\)/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /6\. Restore & Revalidate/i }));
    await waitFor(() => {
      expect(screen.getByText(/RGB Camera Restored & Revalidated Against Prior Reconstruction/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Revalidated Restoration · RGB Camera/i)).toBeInTheDocument();
    expect(screen.getByText("86%")).toBeInTheDocument();

    const pdfBtns = screen.getAllByRole("button", { name: /Download Audit Report|Export Audit PDF/i });
    fireEvent.click(pdfBtns[0]);
    await waitFor(() => {
      expect(requestedUrls.some((u) => u.includes("/api/v1/report/pdf"))).toBe(true);
    });

    URL.createObjectURL = origCreateObjectURL;
    URL.revokeObjectURL = origRevokeObjectURL;
  });

  it("adapts UI dynamically to arbitrary non-CMHT DomainPack (warehouse_amr across Monitor, Profiles & Evaluation)", async () => {
    const jsonOk = (body) => new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
    const amrPack = {
      domain_id: "warehouse_amr",
      display_name: "Warehouse AMR Safety",
      description: "Autonomous mobile robot collision & human-proximity safety.",
      sensor_order: ["cam_front", "chassis_vib", "wheel_odom"],
      core_sensors: ["cam_front", "chassis_vib", "wheel_odom"],
      sensor_display_names: {
        cam_front: "Front Optical Cam",
        chassis_vib: "Chassis Vibration 1D",
        wheel_odom: "Wheel Odometry Bus",
      },
      sensor_short_labels: {
        cam_front: "FrontCam",
        chassis_vib: "Vib1D",
        wheel_odom: "WheelOdom",
      },
      sensors: [
        { sensor_id: "cam_front", display_name: "Front Optical Cam", short_label: "FrontCam", viewer_type: "image_2d", corruption_presets: ["blur"], unit_cost_usd: 140, power_w: 2.5 },
        { sensor_id: "chassis_vib", display_name: "Chassis Vibration 1D", short_label: "Vib1D", viewer_type: "timeseries_1d", channels: ["vx", "vy", "vz"], corruption_presets: ["frozen"], unit_cost_usd: 80, power_w: 0.6 },
        { sensor_id: "wheel_odom", display_name: "Wheel Odometry Bus", short_label: "WheelOdom", viewer_type: "vector_telemetry", channels: ["v_mps", "omega", "slip", "batt"], corruption_presets: ["jitter"], unit_cost_usd: 200, power_w: 1.2 },
      ],
      class_names: ["Obstacle", "Worker", "Pallet"],
      count_buckets: ["Low", "Med", "High"],
      dataset_profiles: ["amr-warehouse-v1"],
      terminology: { sequence_label: "Run", sequence_label_plural: "Runs", sample_label: "Tick", sample_label_plural: "Ticks", monitor_title: "3-Stream AMR Telemetry", unit_label: "AMR Unit" },
      default_sensor_unit_assumption: {
        cam_front: { cost_usd: 140, power_w: 2.5 },
        chassis_vib: { cost_usd: 80, power_w: 0.6 },
        wheel_odom: { cost_usd: 200, power_w: 1.2 },
      },
    };
    const okAmr = { state: "HEALTHY", available: true, telemetry_status: "OBSERVED", synchrony_grade: "EXACT", delta_ms: 4.0, quality: 0.96, gate_weight: 0.34 };

    vi.stubGlobal("fetch", vi.fn(async (url) => {
      const target = String(url);
      if (target.endsWith("/api/v1/health")) {
        return jsonOk({ api_ready: true, model_ready: true, model_source: "local", active_model: { model_ref: "amr-v1", domain_id: "warehouse_amr", dataset_profiles: ["amr-warehouse-v1"], contract_version: "infera-inference-v1" }, database: { mode: "sqlite", connected: true } });
      }
      if (target.endsWith("/api/v1/datasets")) {
        return jsonOk({ domain_id: "warehouse_amr", domain_pack: amrPack, dataset_profiles: ["amr-warehouse-v1"], supported_modalities: amrPack.sensor_order, class_names: amrPack.class_names, count_buckets: amrPack.count_buckets, label_provenance: "Robot lidar/tag ground-truth" });
      }
      if (target.endsWith("/api/v1/presets")) {
        return jsonOk({ domain_id: "warehouse_amr", sensor_order: amrPack.sensor_order, sensor_display_names: amrPack.sensor_display_names, corruption_presets: { cam_front: ["blur"], chassis_vib: ["frozen"] } });
      }
      if (target.endsWith("/api/v1/drives")) {
        return jsonOk({ drives: [{ drive_id: "aisle_run_0", sample_count: 8, splits: ["test"], has_recovery_clip: true, exact_six_fraction: 1.0, sensor_coverage: { cam_front: 1, chassis_vib: 1, wheel_odom: 1 } }] });
      }
      if (target.includes("/api/v1/samples?")) {
        return jsonOk({ samples: [{ sample_id: "aisle_001", drive_id: "aisle_run_0", split: "test" }] });
      }
      if (target.endsWith("/api/v1/samples/aisle_001/sensor-status")) {
        return jsonOk({ sample_id: "aisle_001", support_tier: "full_core", sensor_status: { cam_front: okAmr, chassis_vib: okAmr, wheel_odom: okAmr } });
      }
      if (target.endsWith("/api/v1/samples/aisle_001")) {
        return jsonOk({ sample_id: "aisle_001", drive_id: "aisle_run_0", split: "test", available_streams: amrPack.sensor_order });
      }
      if (target.includes("/preview/chassis_vib")) {
        return jsonOk({ viewer_kind: "timeseries_1d", channels: ["vx", "vy", "vz"], steps: 12, std_mean: 0.245, series: [[0.1, 0.2, 0.3], [0.4, 0.1, 0.2]] });
      }
      if (target.includes("/preview/wheel_odom")) {
        return jsonOk({ viewer_kind: "scalar_vector", channels: ["v_mps", "omega", "slip", "batt"], vector: [1.45, 0.08, 0.01, 86.0] });
      }
      if (target.endsWith("/api/v1/models") || target.endsWith("/api/v1/models/active")) {
        return jsonOk({ ready: true, active_model: { model_ref: "amr-v1", architecture: "InferaMultiModalNet", dataset_profiles: ["amr-warehouse-v1"], contract_version: "infera-inference-v1" }, models: [] });
      }
      if (target.endsWith("/api/v1/runs?limit=15")) return jsonOk({ runs: [] });
      if (target.endsWith("/api/v1/evaluation")) {
        return jsonOk({
          active_model_ready: true,
          summary: { n_samples: 8, macro_f1_supported_classes: 0.84, mean_bucket_acc: 0.88, ece: 0.05, abstain_rate: 0.04, selective_bucket_acc_on_estimate: 0.90 },
          calibration: { temperature: 1.0, abstain_uncertainty_threshold: 0.92, calibrated_calib: { ece: 0.05 } },
          risk_coverage_curve: [{ uncertainty_threshold: 0.92, coverage: 0.96, selective_bucket_acc: 0.90 }],
          default_policy_preview: { threshold: 0.92, coverage: 0.96, selective_bucket_acc: 0.90 },
          per_mask_metrics: [{ mask_name: "all_core", support_tier: "full_core", macro_f1: 0.84, mean_bucket_acc: 0.88, abstain_rate: 0.04 }],
          per_drive_metrics: [{ drive_id: "aisle_run_0", split: "test", macro_f1: 0.84, mean_bucket_acc: 0.88, ece: 0.05 }],
          modality_marginal_contributions: { cam_front: { status: "EVALUATED", helpful_fraction: 0.9, n_eligible_eval_samples: 8, mean_delta_nll: -0.05, val_macro_f1_with: 0.84, val_macro_f1_without: 0.70 } },
          subset_frontier: {
            sensor_order: amrPack.sensor_order,
            default_sensor_unit_assumption: amrPack.default_sensor_unit_assumption,
            subsets: [{ mask_name: "all_amr", candidate_masks: ["111"], macro_f1: 0.84, abstain_rate: 0.04 }],
          },
        });
      }
      return jsonOk({});
    }));

    // 1) Monitor adapts dynamically to timeseries_1d + vector_telemetry + 3-stream header
    const monitorRouter = createMemoryRouter(routesConfig, { initialEntries: ["/sensor-monitor"] });
    const firstRender = render(<App router={monitorRouter} />);
    await waitFor(() => {
      expect(screen.getByText(/3-Stream AMR Telemetry/i)).toBeInTheDocument();
      expect(screen.getByText(/3-Stream Synchrony Audit/i)).toBeInTheDocument();
      expect(screen.getByRole("heading", { name: "Chassis Vibration 1D" })).toBeInTheDocument();
      expect(screen.getByRole("heading", { name: "Wheel Odometry Bus" })).toBeInTheDocument();
      expect(screen.getByText("86.000")).toBeInTheDocument();
    });
    firstRender.unmount();

    // 2) Profiles & Evaluation dynamically render warehouse_amr profile & BOM
    const profilesRouter = createMemoryRouter(routesConfig, { initialEntries: ["/profiles"] });
    const profRender = render(<App router={profilesRouter} />);
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "amr-warehouse-v1" })).toBeInTheDocument();
    });
    expect(screen.queryByRole("heading", { name: "cmht-core3" })).not.toBeInTheDocument();
    profRender.unmount();

    const evalRouter = createMemoryRouter(routesConfig, { initialEntries: ["/evaluation"] });
    render(<App router={evalRouter} />);
    await waitFor(() => {
      expect(screen.getByText("all_amr")).toBeInTheDocument();
      expect(screen.getByText("$420")).toBeInTheDocument();
    });
    fireEvent.change(screen.getByLabelText(/FrontCam scenario cost/i), { target: { value: "240" } });
    await waitFor(() => {
      expect(screen.getByText("$520")).toBeInTheDocument();
    });
  });

  it("renders real V3 object-valued recovery steps and integer stress counts safely on EvaluationPage", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url) => {
        const target = String(url);
        const jsonOk = (data) => new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });
        if (target.endsWith("/api/v1/health")) {
          return jsonOk({ status: "ok", api_ready: true, model_ready: true, database: { mode: "postgres", connected: true } });
        }
        if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: [] });
        if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: {} });
        if (target.endsWith("/api/v1/drives")) return jsonOk({ drives: [] });
        if (target.endsWith("/api/v1/models")) return jsonOk({ models: [] });
        if (target.startsWith("/api/v1/runs")) return jsonOk({ runs: [] });
        if (target.startsWith("/api/v1/samples?")) return jsonOk({ total: 0, samples: [] });
        if (target.endsWith("/api/v1/evaluation")) {
          return jsonOk({
            metrics: { n_samples: 647, macro_f1_supported_classes: 0.400, mean_bucket_acc: 0.752, ece: 0.115, nll: 0.600, brier: 0.347, coverage: 1.0, abstain_rate: 0.0, selective_macro_f1_on_estimate: 0.400 },
            exact6_metrics: { macro_f1_supported_classes: 0.990 },
            calibration: { temperature: 1.460, abstain_uncertainty_threshold: 0.75, uncalibrated_calib: { ece: 0.080 }, calibrated_calib: { ece: 0.094 }, risk_coverage_curve: [], group_metrics: {} },
            stress_tests: {
              sensor_health_eval: {
                precision: 1.0,
                recall: 1.0,
                false_alarm_rate: 0.0,
                configured_recovery_valid_samples_K: 5,
                measured_time_to_recover_steps: { degraded_thermal: 5, missing_rgb: 5 },
              },
              validation_stress_tests: { all_faults_detected: true, exhaustive_63_masks_count: 63 },
              counterfactual_utility: { modalities: {} },
            },
            slices: { per_drive_metrics: [], per_mask_metrics: [] },
          });
        }
        return jsonOk({});
      }),
    );

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/evaluation"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByText("5 steps (K=5)")).toBeInTheDocument();
      expect(screen.getByText("63")).toBeInTheDocument();
      expect(screen.getByText("PASS")).toBeInTheDocument();
    });
  });

  it("renders rich V3 stream contract objects cleanly without [object Object] on ProfilesPage", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url) => {
        const target = String(url);
        const jsonOk = (data) => new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });
        if (target.endsWith("/api/v1/health")) {
          return jsonOk({ status: "ok", api_ready: true, model_ready: true, database: { mode: "postgres", connected: true } });
        }
        if (target.endsWith("/api/v1/datasets")) {
          return jsonOk({
            dataset_profiles: ["cmht-core3", "cmht-exact6"],
            model_config: { image_size: 224, rgb_backbone: "densenet121", thermal_backbone: "densenet121_avgconv", fusion_mode: "transformer" },
            health_thresholds: { max_rgb_hf_mad: 20.0, max_thermal_hf_mad: 16.0, recovery_valid_samples_K: 5 },
            sensor_schema: {
              downtown_e_to_w_bag: { format: "ros2_bag_db3", status: "AUDIT_ONLY_UNLABELED_BAG" },
              drive_dusk_1: {
                rgb: { count: 4929, size: [1280, 720], mode: "RGB" },
                lidar: { count: 4929, schema: { fields: ["x", "y", "z", "intensity"], points: 53650 } },
                gps: { count: 4929, format: "cmht_gps_imu_txt_dir", ext: ".txt" },
              },
            },
          });
        }
        if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: {} });
        if (target.endsWith("/api/v1/drives")) return jsonOk({ drives: [] });
        if (target.endsWith("/api/v1/models") || target.endsWith("/api/v1/models/active")) {
          return jsonOk({ ready: true, active_model: { model_ref: "infera-model:v3-grandmaster", architecture: "InferaMultiModalNet" }, models: [] });
        }
        if (target.startsWith("/api/v1/runs")) return jsonOk({ runs: [] });
        if (target.startsWith("/api/v1/samples?")) return jsonOk({ total: 0, samples: [] });
        return jsonOk({});
      }),
    );

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/profiles"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByText(/224×224 · densenet121 \+ densenet121_avgconv \(transformer\)/i)).toBeInTheDocument();
      expect(screen.getByText(/RGB MAD ≤ 20 · Thermal MAD ≤ 16 · K = 5/i)).toBeInTheDocument();
      expect(screen.getByText(/1280×720 RGB/i)).toBeInTheDocument();
      expect(screen.getByText(/ros2_bag_db3 · AUDIT_ONLY_UNLABELED_BAG/i)).toBeInTheDocument();
    });
    expect(screen.queryByText(/\[object Object\]/)).not.toBeInTheDocument();
  });

  it("keeps ExplainAssistantPanel collapsed until clicked, toggles UNSYNCED/Term guides, fetches POST /api/v1/explain/ai, and labels non-spatial 2x2 proxies", async () => {
    const explainPayloads = [];
    const okSensor = { state: "HEALTHY", available: true, synchrony_grade: "EXACT", delta_ms: 4.0, quality: 1.0, telemetry_status: "OBSERVED", information_state: "OBSERVED", gate_weight: 0.34 };
    const unsyncedSensor = { state: "UNSYNCED", available: false, sync_grade: "APPROXIMATE", synchrony_grade: "APPROXIMATE", delta_ms: 0.0, quality: 0.0, telemetry_status: "UNAVAILABLE", information_state: "UNCERTAIN", gate_weight: 0.0 };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (url, init) => {
        const target = String(url);
        const method = String(init?.method || "GET").toUpperCase();
        const jsonOk = (data) => new Response(JSON.stringify(data), { status: 200, headers: { "Content-Type": "application/json" } });

        if (target.endsWith("/api/v1/health")) {
          return jsonOk({ status: "ok", api_ready: true, model_ready: true, database: { mode: "sqlite", connected: true }, ai_explainer: { configured: false, provider: "local_grounded", model: "gemini-2.5-flash" } });
        }
        if (target.endsWith("/api/v1/datasets")) return jsonOk({ dataset_profiles: ["cmht-core3"] });
        if (target.endsWith("/api/v1/presets")) return jsonOk({ corruption_presets: {} });
        if (target.endsWith("/api/v1/drives")) return jsonOk({ drives: [{ drive_id: "drive_night_rain_2__downtown_sub1", sample_count: 1 }] });
        if (target.endsWith("/api/v1/models")) return jsonOk({ models: [] });
        if (target.endsWith("/api/v1/runs?limit=15")) return jsonOk({ runs: [] });
        if (target.startsWith("/api/v1/samples?")) return jsonOk({ total: 1, samples: [{ sample_id: "drive_night_rain_2__downtown_sub1_test_0000" }] });
        if (target.includes("/sensor-status")) {
          return jsonOk({
            support_tier: "core3_only",
            sensor_status: { rgb: okSensor, thermal: okSensor, lidar: okSensor, radar_cmht: unsyncedSensor, imu: unsyncedSensor, gps: unsyncedSensor },
          });
        }
        if (target.includes("/api/v1/inference/") && method === "POST") {
          return jsonOk({
            run_id: "run_ai_test_1",
            sample_id: "drive_night_rain_2__downtown_sub1_test_0000",
            decision: "ESTIMATE",
            support_tier: "partial_core",
            uncertainty_score: 0.36,
            latency_ms: 9.2,
            sensor_status: { rgb: { state: "MISSING", available: false, quality: 0, gate_weight: 0, telemetry_status: "UNAVAILABLE", information_state: "INFERRED" }, thermal: okSensor, lidar: okSensor, radar_cmht: unsyncedSensor, imu: unsyncedSensor, gps: unsyncedSensor },
            scene_state: { Car: { count_bucket: "1", presence_prob: 0.85, status: "INFERRED", information_state: "INFERRED", bucket_probs: { 0: 0.15, 1: 0.75, "2+": 0.1 } } },
            reconstruction: {
              has_reconstruction: true,
              history_frames_available: 0,
              reconstructed_modalities: {
                rgb: {
                  sensor_id: "rgb",
                  sensor_label: "RGB Camera",
                  failure_state: "MISSING",
                  information_state: "INFERRED",
                  reconstructable: true,
                  what_was_lost: "Color textures and lane lines",
                  why_inferred: "Estimated from Thermal IR (52%) + LiDAR 3D (48%).",
                  contributor_weights: { thermal: 0.52, lidar: 0.48 },
                  reconstructed_representation: { quad_labels: ["NW", "NE", "SW", "SE"], spatial_map_2x2: [0.6, 0.4, 0.7, 0.5], range_labels: ["Near", "Mid", "Far"], range_profile_3: [0.5, 0.3, 0.2], activity_scalar: 0.55, presence_prior: 0.85 },
                  reconstruction_confidence: 0.78,
                  limitations: "Surface paint colors are unobserved.",
                },
                gps: {
                  sensor_id: "gps",
                  sensor_label: "GPS / GNSS",
                  failure_state: "UNSYNCED",
                  information_state: "UNCERTAIN",
                  reconstructable: false,
                  what_was_lost: "Global planar displacement and heading lock",
                  why_inferred: "Isolated due to APPROXIMATE capture timestamps; showing shared scene proxy.",
                  contributor_weights: { thermal: 0.52, lidar: 0.48 },
                  reconstructed_representation: { quad_labels: ["NW", "NE", "SW", "SE"], spatial_map_2x2: [0.6, 0.4, 0.7, 0.5], range_labels: ["Near", "Mid", "Far"], range_profile_3: [0.5, 0.3, 0.2], activity_scalar: 0.55, presence_prior: 0.85 },
                  reconstruction_confidence: 0.32,
                  limitations: "Absolute geo coordinates cannot be locked without GPS.",
                },
              },
            },
            revalidation: { has_revalidation: false, sensors: {} },
          });
        }
        if (target.endsWith("/api/v1/explain/ai") && method === "POST") {
          explainPayloads.push(JSON.parse(init.body || "{}"));
          return jsonOk({
            mode: "deterministic_grounded",
            llm_configured: false,
            model: "gemini-2.5-flash",
            explanation: {
              headline: "Safe ESTIMATE active on surviving Thermal + LiDAR while RGB is offline.",
              sensor_story: "RGB dropped; Radar, IMU, and GPS are UNSYNCED due to APPROXIMATE timestamps.",
              reconstruction_explained: "2x2 proxy reflects shared scene activity, while GPS absolute coordinates stay unobserved.",
              safety_recommendation: "Keep monitoring at 64% certainty and prepare operator handoff if uncertainty exceeds 0.75.",
              cited_metrics: ["Decision ESTIMATE", "Certainty 64%", "3 UNSYNCED dataset buses"],
            },
          });
        }
        return jsonOk({});
      }),
    );

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/overview"] });
    render(<App router={router} />);

    await waitFor(
      () => {
        expect(screen.getByRole("button", { name: /2\. Disconnect Camera \(RGB\)/i })).toBeEnabled();
        expect(screen.getByRole("button", { name: /Why 3 Sensors Are UNSYNCED\?/i })).toBeInTheDocument();
        expect(screen.getByRole("button", { name: /Telemetry Glossary/i })).toBeInTheDocument();
      },
      { timeout: 5000 },
    );

    // Trigger inference run so telemetry-backed AI briefing and reconstruction evidence activate
    fireEvent.click(screen.getByRole("button", { name: /2\. Disconnect Camera \(RGB\)/i }));

    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Generate AI Explanation/i })).toBeInTheDocument();
    });

    // Collapsed by default
    expect(screen.queryByText(/Operator Telemetry Glossary/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/AI Incident Briefing/i)).not.toBeInTheDocument();

    // Non-spatial GPS card uses Shared 2x2 Scene Context Proxy while optical RGB uses Reconstructed 2x2 Spatial Activity
    expect(screen.getByText(/Shared 2×2 Scene Context Proxy/i)).toBeInTheDocument();
    expect(screen.getByText(/Reconstructed 2×2 Spatial Activity/i)).toBeInTheDocument();

    // Toggle UNSYNCED guide
    fireEvent.click(screen.getByRole("button", { name: /Why 3 Sensors Are UNSYNCED\?/i }));
    expect(screen.getByText(/INFERA intentionally isolates them as/i)).toBeInTheDocument();

    // Toggle telemetry glossary
    fireEvent.click(screen.getByRole("button", { name: /Telemetry Glossary/i }));
    expect(screen.getByText(/Operator Telemetry Glossary/i)).toBeInTheDocument();

    // Request grounded AI briefing
    fireEvent.click(screen.getByRole("button", { name: /Generate AI Explanation/i }));
    await waitFor(() => {
      expect(screen.getByText(/AI Incident Briefing/i)).toBeInTheDocument();
      expect(screen.getByText(/Deterministic System Brief/i)).toBeInTheDocument();
      expect(screen.getByText(/Safe ESTIMATE active on surviving Thermal \+ LiDAR while RGB is offline\./i)).toBeInTheDocument();
      expect(screen.getByText("Certainty 64%")).toBeInTheDocument();
    });
    expect(explainPayloads).toHaveLength(1);
    expect(explainPayloads[0].run_id).toBe("run_ai_test_1");
  });

  it("requests scope=policy on Evaluation without ad-hoc runs/sims and scope=recovery on Recovery Timeline", async () => {
    const requestedUrls = [];
    const origCreateObjectURL = URL.createObjectURL;
    const origRevokeObjectURL = URL.revokeObjectURL;
    URL.createObjectURL = vi.fn(() => "blob:mock-scoped-pdf");
    URL.revokeObjectURL = vi.fn();

    const jsonOk = (body) => new Response(JSON.stringify(body), { status: 200, headers: { "Content-Type": "application/json" } });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url, init = {}) => {
        const target = String(url);
        requestedUrls.push(target);
        const method = String(init.method || "GET").toUpperCase();
        if (target.includes("/api/v1/report/pdf")) {
          return new Response(new Blob(["%PDF-1.4\n%mock\n"], { type: "application/pdf" }), {
            status: 200,
            headers: { "Content-Type": "application/pdf" },
          });
        }
        if (target.endsWith("/api/v1/health")) {
          return jsonOk({ api_ready: true, model_ready: true, database: { mode: "sqlite" }, active_model: { model_ref: "infera-model:v3-grandmaster" } });
        }
        if (target.endsWith("/api/v1/datasets")) {
          return jsonOk({ domain_id: "cmht", supported_modalities: ["rgb", "thermal", "lidar", "radar_cmht", "imu", "gps"], health_thresholds: { recovery_valid_samples_K: 5 } });
        }
        if (target.endsWith("/api/v1/presets")) return jsonOk({});
        if (target.endsWith("/api/v1/drives")) return jsonOk({ drives: [{ drive_id: "drive_night_rain_2__downtown_sub1", sample_count: 24 }] });
        if (target.includes("/api/v1/samples?")) return jsonOk({ samples: [{ sample_id: "s0", drive_id: "drive_night_rain_2__downtown_sub1" }] });
        if (target.includes("/sensor-status")) return jsonOk({ sensor_status: { rgb: { available: true, state: "HEALTHY" } } });
        if (target.endsWith("/api/v1/models")) return jsonOk({ models: [], active_model: { model_ref: "infera-model:v3-grandmaster" } });
        if (target.endsWith("/api/v1/runs?limit=15")) return jsonOk({ runs: [{ run_id: "run_prev_fault_9", sample_id: "s0", decision: "ABSTAIN", uncertainty_score: 1.0 }] });
        if (target.endsWith("/api/v1/evaluation")) {
          return jsonOk({
            metrics: { macro_f1_supported_classes: 0.328, mean_bucket_acc: 0.76, ece: 0.05, nll: 0.558, brier: 0.384, coverage: 1.0, abstain_rate: 0.0 },
            exact6_metrics: { macro_f1_supported_classes: 0.99 },
            calibration: { temperature: 0.958, abstain_uncertainty_threshold: 0.75, uncalibrated_calib: { ece: 0.082 }, calibrated_calib: { ece: 0.05 }, risk_coverage_curve: [] },
            stress_tests: { sensor_health_eval: { precision: 1, recall: 1, false_alarm_rate: 0 }, validation_stress_tests: {} },
            slices: { per_drive_metrics: [], per_mask_metrics: [] },
            subset_frontier: { subsets: [] },
            default_policy_preview: { threshold: 0.75, coverage: 1.0, abstain_rate: 0.0, selective_bucket_acc: 0.86 },
          });
        }
        if (target.endsWith("/api/v1/recovery/simulate") && method === "POST") {
          return jsonOk({
            sim_id: "sim_lidar_degraded_42",
            clip_drive_id: "drive_night_rain_2__downtown_sub1",
            faulty_sensor: "lidar",
            fault_mode: "DEGRADED",
            outage_start: 2,
            outage_end: 4,
            n_steps: 4,
            recovered_steps: 5,
            recovery_valid_samples_K: 5,
            revalidation_summary: { revalidated: true, mean_agreement: 0.89, mean_mae: 0.102, final_recalibration_gain: 0.95 },
            situation_summary: { overall_information_state: "REVALIDATED", summary: "LiDAR recovered." },
            steps: [{ step_index: 0, sample_id: "s0", faulty_sensor_state: "HEALTHY", faulty_sensor_quality: 1.0, faulty_sensor_gate_weight: 0.2, uncertainty_score: 0.51, scene_state: {} }],
          });
        }
        return jsonOk({});
      }),
    );

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/evaluation"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getAllByRole("button", { name: /Download Audit Report \(PDF\)/i }).length).toBeGreaterThanOrEqual(2);
    });

    const evalButtons = screen.getAllByRole("button", { name: /Download Audit Report \(PDF\)/i });
    fireEvent.click(evalButtons[evalButtons.length - 1]);
    await waitFor(() => {
      const pdfUrl = requestedUrls.find((u) => u.includes("/api/v1/report/pdf") && u.includes("scope=policy"));
      expect(pdfUrl).toBeTruthy();
      expect(pdfUrl).toContain("tau=0.75");
      expect(pdfUrl).not.toContain("run_id=");
      expect(pdfUrl).not.toContain("sim_id=");
      expect(pdfUrl).not.toContain("sample_id=");
    });

    // Navigate to Recovery Timeline, trigger simulation, and click topbar PDF button
    fireEvent.click(screen.getByRole("link", { name: /Recovery Timeline/i }));
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /LiDAR Rain Degraded/i })).toBeEnabled();
    });
    fireEvent.click(screen.getByRole("button", { name: /LiDAR Rain Degraded/i }));
    await waitFor(() => {
      expect(screen.getByText(/sim_lidar_degraded_42/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: /Download Audit Report \(PDF\)/i }));
    await waitFor(() => {
      const recUrl = requestedUrls.find((u) => u.includes("/api/v1/report/pdf") && u.includes("scope=recovery"));
      expect(recUrl).toBeTruthy();
      expect(recUrl).toContain("sim_id=sim_lidar_degraded_42");
      expect(recUrl).not.toContain("run_id=");
    });

    URL.createObjectURL = origCreateObjectURL;
    URL.revokeObjectURL = origRevokeObjectURL;
  });
});
