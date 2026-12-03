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

describe("INFERA frontend observatory, Sensor Monitor, Profiles & API integration", () => {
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
    expect(screen.getByText(/Raw Inference & Provenance Payload/i)).toBeInTheDocument();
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
    expect(screen.getByRole("option", { name: "contrast_loss" })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: "occlusion" })).toBeInTheDocument();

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
