import fs from "node:fs";
import path from "node:path";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { createMemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

import { App } from "../app/App.jsx";
import { routesConfig } from "../app/router.jsx";
import { InferaApiError, getAdminToken, setAdminToken } from "../api/client.js";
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

describe("INFERA Phase 6 frontend shell, telemetry primitives, Landing & Login", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    window.sessionStorage.clear();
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
    expect(screen.getByText("Current implementation")).toBeInTheDocument();

    const lidarNode = screen.getByRole("button", { name: /Cycle simulated state of LiDAR/i });
    fireEvent.click(lidarNode);
    expect(screen.getByRole("button", { name: /Cycle simulated state of LiDAR/i })).toHaveAttribute("data-state", "missing");
  });

  it("renders split-panel LoginPage without checking or persisting secrets", () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ api_ready: false }), { status: 200 })),
    );

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/login"] });
    render(<App router={router} />);

    expect(screen.getByRole("heading", { name: /Enter the observatory\./i })).toBeInTheDocument();
    expect(screen.getByText(/One core\. Changing evidence\./i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Enter Console/i })).toBeInTheDocument();
  });

  it("renders Overview telemetry primitives (Constellation, IntegrityMeter, SceneStateCard, UncertaintyPanel, MissionTracker)", async () => {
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
      expect(screen.getByText("API + DB READY")).toBeInTheDocument();
      expect(screen.getByText("ALL REQUESTED")).toBeInTheDocument();
    });
    expect(screen.getByText("POSTGRES")).toBeInTheDocument();
    expect(screen.getByText("run_persisted_1")).toBeInTheDocument();
    expect(screen.getByText(/LVL /i)).toBeInTheDocument();

    const runBtn = screen.getByRole("button", { name: /Run Calibrated Inference/i });
    await waitFor(() => expect(runBtn).toBeEnabled());
    fireEvent.click(runBtn);

    await waitFor(() => {
      expect(screen.getByText(/Calibrated Scene Entropy/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/72%/)).toBeInTheDocument();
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
    expect(screen.getAllByText("OFFLINE").length).toBeGreaterThanOrEqual(2);
  });

  it("renders upcoming module route cleanly via router", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => new Response(JSON.stringify({ status: "ok", api_ready: true }), { status: 200 })),
    );

    const router = createMemoryRouter(routesConfig, { initialEntries: ["/recovery"] });
    render(<App router={router} />);

    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Recovery Timeline" })).toBeInTheDocument();
    });
    expect(screen.getByText(/POST \/api\/v1\/recovery\/simulate/i)).toBeInTheDocument();
  });
});
