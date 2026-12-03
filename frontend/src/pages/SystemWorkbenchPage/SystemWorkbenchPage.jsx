import { useState } from "react";
import { Activity, AlertTriangle, CheckCircle2, Cpu, Database, Eye, Play, ShieldAlert } from "lucide-react";

import { getSamplePreviewUrl } from "../../api/samples.js";
import { useInfera } from "../../state/InferaContext.jsx";
import styles from "./SystemWorkbenchPage.module.css";

const SENSORS = ["rgb", "thermal", "lidar", "radar_cmht", "imu", "gps"];

function _tone(val) {
  return String(val || "unknown").toLowerCase();
}

export function SystemWorkbenchPage() {
  const {
    health,
    drives,
    samples,
    runs,
    selectedDriveId,
    setSelectedDriveId,
    selectedSampleId,
    setSelectedSampleId,
    sensorStatusData,
    latestInference,
    latestProvenance,
    latestRecovery,
    loading,
    inferring,
    simulatingRecovery,
    error,
    actionError,
    executeInference,
    runQuickRecoveryProbe,
  } = useInfera();

  const [previewBlur, setPreviewBlur] = useState(false);

  const dbInfo = health?.database || {};
  const activeModel = health?.active_model;
  const sensorMap = sensorStatusData?.sensor_status || {};
  const sceneState = latestInference?.scene_state || {};

  const rgbUrl = selectedSampleId
    ? getSamplePreviewUrl(selectedSampleId, "rgb", previewBlur ? { corruptionType: "blur", severity: 3 } : {})
    : "";
  const thermalUrl = selectedSampleId ? getSamplePreviewUrl(selectedSampleId, "thermal") : "";

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">INFERA Live Stack Integration Workbench</span>
          <h1 className={styles.title}>Backend · Neon PostgreSQL · Multimodal Inference Probe</h1>
          <p className={styles.subtitle}>
            Inspect live Flask readiness, PostgreSQL persistence, held-out shard streams, calibrated uncertainty, and
            strict epistemic boundaries end-to-end.
          </p>
        </div>
        <div className={styles.headerActions}>
          <button
            type="button"
            className="sf-btn-primary"
            onClick={() => void executeInference({ mode: "accuracy_first" })}
            disabled={!selectedSampleId || inferring || !health?.model_ready}
          >
            <Play size={15} />
            <span>{inferring ? "Running Inference..." : "Run Calibrated Inference"}</span>
          </button>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() =>
              void executeInference({
                requested_availability_mask: Object.fromEntries(SENSORS.map((s) => [s, false])),
                compare_baseline: false,
              })
            }
            disabled={!selectedSampleId || inferring || !health?.model_ready}
          >
            <ShieldAlert size={15} />
            <span>Verify Zero-Evidence ABSTAIN</span>
          </button>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() => void runQuickRecoveryProbe()}
            disabled={simulatingRecovery || !health?.model_ready}
          >
            <Activity size={15} />
            <span>{simulatingRecovery ? "Simulating..." : "Probe Recovery Clip"}</span>
          </button>
        </div>
      </div>

      {(error || actionError) && (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} />
          <span>{error || actionError}</span>
        </div>
      )}

      {/* Telemetry & Database Readiness Cards */}
      <section className={`${styles.kpiGrid} sf-animate-stagger-1`} aria-label="Runtime connectivity status">
        <article className="sf-card">
          <div className={styles.kpiHead}>
            <span className="sf-data-label">Database Engine</span>
            <Database size={15} className={styles.accentTeal} />
          </div>
          <div className={styles.kpiValue}>{dbInfo.connected ? String(dbInfo.mode).toUpperCase() : "OFFLINE"}</div>
          <div className={styles.kpiMeta}>{dbInfo.target_masked || (loading ? "Checking connection..." : "Not available")}</div>
        </article>

        <article className="sf-card">
          <div className={styles.kpiHead}>
            <span className="sf-data-label">Active Model Bundle</span>
            <Cpu size={15} className={styles.accentBlue} />
          </div>
          <div className={styles.kpiValue}>{activeModel?.model_ref || "STANDBY"}</div>
          <div className={styles.kpiMeta}>
            Source: {health?.model_source || "unknown"} · Calib: {activeModel?.calibration_ref || "n/a"}
          </div>
        </article>

        <article className="sf-card">
          <div className={styles.kpiHead}>
            <span className="sf-data-label">Deploy Profile Switch</span>
            <CheckCircle2 size={15} className={styles.accentBrass} />
          </div>
          <div className={styles.kpiValue}>{String(health?.deploy_profile || "standard").toUpperCase()}</div>
          <div className={styles.kpiMeta}>
            Rollback: {health?.budget?.keep_live_rollback_in_memory ? "In-Memory" : "Lazy Reload (Render Free)"} · LRU{" "}
            {health?.budget?.replay_shard_lru_max ?? "-"}
          </div>
        </article>

        <article className="sf-card">
          <div className={styles.kpiHead}>
            <span className="sf-data-label">Persisted DB Runs</span>
            <Activity size={15} className={styles.accentTeal} />
          </div>
          <div className={styles.kpiValue}>{runs.length}</div>
          <div className={styles.kpiMeta}>
            Auth: {health?.auth?.mode || "n/a"} · Drives indexed: {drives.length}
          </div>
        </article>
      </section>

      {/* Dataset Context Controls */}
      <section className={`${styles.selectorRow} sf-animate-stagger-2`}>
        <div className={styles.selectorField}>
          <label className="sf-data-label" htmlFor="drive-select">
            Held-out Replay Drive
          </label>
          <select
            id="drive-select"
            className="sf-select"
            value={selectedDriveId}
            onChange={(e) => setSelectedDriveId(e.target.value)}
          >
            {drives.length === 0 && <option value="">No drives loaded</option>}
            {drives.map((d) => (
              <option key={d.drive_id} value={d.drive_id}>
                {d.drive_id} ({d.sample_count} samples{d.has_recovery_clip ? " · recovery clip" : ""})
              </option>
            ))}
          </select>
        </div>

        <div className={styles.selectorField}>
          <label className="sf-data-label" htmlFor="sample-select">
            Synchronized Frame Sample
          </label>
          <select
            id="sample-select"
            className="sf-select"
            value={selectedSampleId}
            onChange={(e) => setSelectedSampleId(e.target.value)}
          >
            {samples.length === 0 && <option value="">No samples available</option>}
            {samples.map((s) => (
              <option key={s.sample_id} value={s.sample_id}>
                {s.sample_id}
              </option>
            ))}
          </select>
        </div>
      </section>

      {/* Live Replay Streams + 6-Sensor Health */}
      <section className={`${styles.twoColGrid} sf-animate-stagger-2`}>
        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Live Held-Out Camera & Thermal Shards</h2>
              <p className={styles.cardNote}>Decoded directly from .npz shards by Flask ReplayService</p>
            </div>
            <button
              type="button"
              className="sf-btn-ghost"
              onClick={() => setPreviewBlur((prev) => !prev)}
              disabled={!selectedSampleId}
            >
              <Eye size={14} />
              <span>{previewBlur ? "Show Clean RGB" : "Preview Blur Sev-3"}</span>
            </button>
          </div>

          <div className={styles.mediaGrid}>
            <figure className={styles.mediaBox}>
              <figcaption className={styles.mediaCaption}>
                <span>RGB Stream {previewBlur ? "(Blurred Sev-3 Preview)" : "(Raw Unnormalized)"}</span>
                <span className="sf-badge" data-tone={previewBlur ? "degraded" : _tone(sensorMap.rgb?.state)}>
                  {previewBlur ? "PREVIEW FAULT" : sensorMap.rgb?.state || "LOADING"}
                </span>
              </figcaption>
              {rgbUrl ? (
                <img className={styles.streamImg} src={rgbUrl} alt={`RGB stream for ${selectedSampleId}`} />
              ) : (
                <div className={styles.emptyMedia}>Waiting for sample selection...</div>
              )}
            </figure>

            <figure className={styles.mediaBox}>
              <figcaption className={styles.mediaCaption}>
                <span>Thermal IR (Pseudo-Colormap)</span>
                <span className="sf-badge" data-tone={_tone(sensorMap.thermal?.state)}>
                  {sensorMap.thermal?.state || "LOADING"}
                </span>
              </figcaption>
              {thermalUrl ? (
                <img className={styles.streamImg} src={thermalUrl} alt={`Thermal IR stream for ${selectedSampleId}`} />
              ) : (
                <div className={styles.emptyMedia}>Waiting for sample selection...</div>
              )}
            </figure>
          </div>
        </article>

        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Pre-Normalization 6-Stream Audit</h2>
              <p className={styles.cardNote}>
                Support Tier:{" "}
                <strong className={styles.accentTeal}>{sensorStatusData?.support_tier || "awaiting sample"}</strong>
              </p>
            </div>
          </div>

          <div className="sf-table-wrap">
            <table className="sf-table">
              <thead>
                <tr>
                  <th>Stream</th>
                  <th>Health</th>
                  <th>Sync Grade</th>
                  <th>Delta ms</th>
                  <th>Quality</th>
                  <th>Boundary</th>
                </tr>
              </thead>
              <tbody>
                {SENSORS.map((sensor) => {
                  const st = sensorMap[sensor];
                  return (
                    <tr key={sensor}>
                      <td className="sf-mono">{sensor}</td>
                      <td>
                        <span className="sf-badge" data-tone={_tone(st?.state)}>
                          {st?.state || "UNKNOWN"}
                        </span>
                      </td>
                      <td className="sf-mono">{st?.synchrony_grade || "-"}</td>
                      <td className="sf-mono">{st?.delta_ms != null ? st.delta_ms : "-"}</td>
                      <td className="sf-mono">{st?.quality != null ? Number(st.quality).toFixed(2) : "-"}</td>
                      <td>
                        <span className="sf-badge" data-tone={_tone(st?.telemetry_status)}>
                          {st?.telemetry_status || "UNAVAILABLE"}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </article>
      </section>

      {/* Inference Output + Persisted Neon DB History */}
      <section className={`${styles.twoColGrid} sf-animate-stagger-3`}>
        <article className={`sf-card ${styles.fullWidthCard}`}>
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Live Inference Output & Epistemic Provenance</h2>
              <p className={styles.cardNote}>
                {latestInference
                  ? `Run ${latestInference.run_id} · ${latestInference.latency_ms} ms · ${latestInference.support_tier}`
                  : "Trigger Run Calibrated Inference above to verify PyTorch + DB save."}
              </p>
            </div>
            {latestInference && (
              <span className="sf-badge" data-tone={_tone(latestInference.decision)}>
                {latestInference.decision}
              </span>
            )}
          </div>

          {latestInference ? (
            <>
              {latestInference.abstain_reason && (
                <div className={styles.abstainBox}>
                  <strong>Abstention Triggered:</strong> {latestInference.abstain_reason}
                </div>
              )}
              <div className={styles.classGrid}>
                {Object.entries(sceneState).map(([cls, info]) => (
                  <div key={cls} className={styles.classItem}>
                    <div className={styles.classTop}>
                      <strong>{cls}</strong>
                      <span className="sf-badge" data-tone={_tone(info.status)}>
                        {info.status}
                      </span>
                    </div>
                    <div className={styles.classBucket}>
                      Bucket: <strong className="sf-mono">{info.count_bucket}</strong> · P(present):{" "}
                      <span className="sf-mono">
                        {info.presence_prob != null ? Number(info.presence_prob).toFixed(2) : "ABSTAINED"}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
              {latestProvenance && (
                <div className={styles.provFooter}>
                  Persisted provenance fields verified in DB: <strong>{latestProvenance.fields?.length || 0}</strong> ·
                  Entropy: <strong>{latestInference.uncertainty_score}</strong>
                </div>
              )}
            </>
          ) : (
            <div className={styles.emptyPanel}>
              No live inference executed in this browser session yet. Click <strong>Run Calibrated Inference</strong> or{" "}
              <strong>Verify Zero-Evidence ABSTAIN</strong> above.
            </div>
          )}

          {latestRecovery && (
            <div className={styles.recoveryBox}>
              <strong>Recovery Simulation ({latestRecovery.sim_id}):</strong> {latestRecovery.faulty_sensor}{" "}
              {latestRecovery.fault_mode} outage [{latestRecovery.outage_start}, {latestRecovery.outage_end}) → recovered
              in <strong>{latestRecovery.recovered_steps ?? "N/A"}</strong> steps ({latestRecovery.total_latency_ms}{" "}
              ms)
            </div>
          )}
        </article>

        <article className={`sf-card ${styles.fullWidthCard}`}>
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Persisted Database Run Trail</h2>
              <p className={styles.cardNote}>Loaded from GET /api/v1/runs ({dbInfo.mode || "db"})</p>
            </div>
          </div>

          {runs.length === 0 ? (
            <div className={styles.emptyPanel}>No persisted inference runs yet — trigger one to populate DB.</div>
          ) : (
            <div className="sf-table-wrap">
              <table className="sf-table">
                <thead>
                  <tr>
                    <th>Run ID</th>
                    <th>Sample</th>
                    <th>Decision</th>
                    <th>Support Tier</th>
                    <th>Uncertainty</th>
                    <th>Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r) => (
                    <tr key={r.run_id}>
                      <td className="sf-mono">{r.run_id}</td>
                      <td className="sf-mono">{r.sample_id}</td>
                      <td>
                        <span className="sf-badge" data-tone={_tone(r.decision)}>
                          {r.decision}
                        </span>
                      </td>
                      <td className="sf-mono">{r.support_tier}</td>
                      <td className="sf-mono">{Number(r.uncertainty_score).toFixed(3)}</td>
                      <td className="sf-mono">{r.latency_ms} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </article>
      </section>
    </div>
  );
}
