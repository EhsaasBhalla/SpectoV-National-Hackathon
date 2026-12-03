import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  Cpu,
  Database,
  Eye,
  Play,
  ShieldAlert,
} from "lucide-react";

import { getSamplePreviewUrl } from "../../api/samples.js";
import { IntegrityMeter } from "../../components/IntegrityMeter/IntegrityMeter.jsx";
import { SceneStateCard } from "../../components/SceneStateCard/SceneStateCard.jsx";
import { SensorConstellation } from "../../components/SensorConstellation/SensorConstellation.jsx";
import { SensorStatusCard } from "../../components/SensorStatusCard/SensorStatusCard.jsx";
import { TimestampHealthRow } from "../../components/TimestampHealthRow/TimestampHealthRow.jsx";
import { UncertaintyPanel } from "../../components/UncertaintyPanel/UncertaintyPanel.jsx";
import { useInfera } from "../../state/InferaContext.jsx";
import { SENSOR_IDS, SENSOR_SHORT_LABELS } from "../../utils/sensorState.js";
import styles from "./OverviewPage.module.css";

function _tone(val) {
  return String(val || "unknown").toLowerCase();
}

export function OverviewPage() {
  const {
    health,
    drives,
    samples,
    runs,
    selectedDriveId,
    setSelectedDriveId,
    selectedSampleId,
    setSelectedSampleId,
    setSelectedRunId,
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
  const [focusedSensor, setFocusedSensor] = useState("rgb");
  const [rgbFailed, setRgbFailed] = useState(false);
  const [thermalFailed, setThermalFailed] = useState(false);

  const dbInfo = health?.database || {};
  const activeModel = health?.active_model;
  const activeSensorMap = latestInference?.sensor_status || sensorStatusData?.sensor_status || {};
  const sceneState = latestInference?.scene_state || {};

  const constellationSensors = SENSOR_IDS.map((id) => {
    const st = activeSensorMap[id];
    return {
      id,
      label: SENSOR_SHORT_LABELS[id],
      state: st?.state || "UNKNOWN",
      statusLabel: st?.state || "UNKNOWN",
    };
  });
  const availableCount = SENSOR_IDS.filter((id) => Boolean(activeSensorMap[id]?.available)).length;

  const rgbUrl = selectedSampleId
    ? getSamplePreviewUrl(selectedSampleId, "rgb", previewBlur ? { corruptionType: "blur", severity: 3 } : {})
    : "";
  const thermalUrl = selectedSampleId ? getSamplePreviewUrl(selectedSampleId, "thermal") : "";

  useEffect(() => {
    setRgbFailed(false);
  }, [rgbUrl]);

  useEffect(() => {
    setThermalFailed(false);
  }, [thermalUrl]);

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">INFERA Live Stack Observatory</span>
          <h1 className={styles.title}>Multimodal Sensor Fusion · Neon DB · Epistemic Console</h1>
          <p className={styles.subtitle}>
            Inspect synchronized shard telemetry, live constellation health, calibrated probabilities, and PostgreSQL
            provenance trails in real time.
          </p>
        </div>
        <div className={styles.headerActions}>
          <button
            type="button"
            className="sf-btn-primary"
            onClick={() => void executeInference({ mode: "accuracy_first" })}
            disabled={!selectedSampleId || inferring || !health?.model_ready}
          >
            <Play size={15} aria-hidden="true" />
            <span>{inferring ? "Running Inference..." : "Run Calibrated Inference"}</span>
          </button>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() =>
              void executeInference({
                requested_availability_mask: Object.fromEntries(SENSOR_IDS.map((s) => [s, false])),
                compare_baseline: false,
              })
            }
            disabled={!selectedSampleId || inferring || !health?.model_ready}
          >
            <ShieldAlert size={15} aria-hidden="true" />
            <span>Verify Zero-Evidence ABSTAIN</span>
          </button>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() => void runQuickRecoveryProbe()}
            disabled={simulatingRecovery || !health?.model_ready}
          >
            <Activity size={15} aria-hidden="true" />
            <span>{simulatingRecovery ? "Simulating..." : "Probe Recovery Clip"}</span>
          </button>
        </div>
      </div>

      {(error || actionError) && (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{error || actionError}</span>
        </div>
      )}

      {/* Telemetry & Database Readiness Cards */}
      <section className={`${styles.kpiGrid} sf-animate-stagger-1`} aria-label="Runtime connectivity status">
        <article className="sf-card">
          <div className={styles.kpiHead}>
            <span className="sf-data-label">Database Engine</span>
            <Database size={15} className={styles.accentTeal} aria-hidden="true" />
          </div>
          <div className={styles.kpiValue}>{dbInfo.connected ? String(dbInfo.mode).toUpperCase() : "OFFLINE"}</div>
          <div className={styles.kpiMeta}>{dbInfo.target_masked || (loading ? "Checking connection..." : "Not available")}</div>
        </article>

        <article className="sf-card">
          <div className={styles.kpiHead}>
            <span className="sf-data-label">Active Model Bundle</span>
            <Cpu size={15} className={styles.accentBlue} aria-hidden="true" />
          </div>
          <div className={styles.kpiValue}>{activeModel?.model_ref || "STANDBY"}</div>
          <div className={styles.kpiMeta}>
            Source: {health?.model_source || "unknown"} · Calib: {activeModel?.calibration_ref || "n/a"}
          </div>
        </article>

        <article className="sf-card">
          <div className={styles.kpiHead}>
            <span className="sf-data-label">Deploy Profile Switch</span>
            <CheckCircle2 size={15} className={styles.accentBrass} aria-hidden="true" />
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
            <Activity size={15} className={styles.accentTeal} aria-hidden="true" />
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

        <div className={styles.quickLinks}>
          <Link to="/sensor-monitor" className="sf-btn-ghost">
            <span>Open 6-Stream Monitor</span>
            <ArrowUpRight size={14} aria-hidden="true" />
          </Link>
          <Link to="/profiles" className="sf-btn-ghost">
            <span>Dataset Profiles</span>
            <ArrowUpRight size={14} aria-hidden="true" />
          </Link>
        </div>
      </section>

      {/* Live Hexagonal Sensor Constellation + Integrity Gauge */}
      <section className={`${styles.constellationGrid} sf-animate-stagger-2`}>
        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Live Multimodal Network Topology</h2>
              <p className={styles.cardNote}>
                Support Tier:{" "}
                <strong className={styles.accentTeal}>
                  {latestInference?.support_tier || sensorStatusData?.support_tier || "awaiting sample"}
                </strong>
              </p>
            </div>
          </div>
          <SensorConstellation
            sensors={constellationSensors}
            focused={focusedSensor}
            onNodeClick={(id) => setFocusedSensor(id)}
            legendNote="Live states reflect current Flask health + fault masks · click any sensor to focus card"
          />
        </article>

        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Modality Support &amp; Timestamp Alignment</h2>
              <p className={styles.cardNote}>Focused stream: {focusedSensor}</p>
            </div>
          </div>
          <div className={styles.meterWrap}>
            <IntegrityMeter armed={availableCount} total={SENSOR_IDS.length} />
          </div>
          <div className={styles.railGrid}>
            {SENSOR_IDS.map((sid) => (
              <SensorStatusCard
                key={sid}
                sensorId={sid}
                status={activeSensorMap[sid]}
                selected={focusedSensor === sid}
                onSelect={setFocusedSensor}
              />
            ))}
          </div>
        </article>
      </section>

      {/* Timestamp Synchrony Table + Visual Shards */}
      <section className={`${styles.twoColGrid} sf-animate-stagger-2`}>
        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Timestamp Alignment &amp; Telemetry Boundaries</h2>
              <p className={styles.cardNote}>Anchor offset relative to 150 ms max-age contract</p>
            </div>
          </div>
          <div className={styles.syncTable}>
            {SENSOR_IDS.map((sid) => (
              <TimestampHealthRow key={sid} sensorId={sid} status={activeSensorMap[sid]} />
            ))}
          </div>
        </article>

        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Live Held-Out Camera &amp; Thermal Shards</h2>
              <p className={styles.cardNote}>Decoded directly from .npz shards by Flask ReplayService</p>
            </div>
            <div className={styles.mediaActions}>
              <button
                type="button"
                className="sf-btn-ghost"
                onClick={() => setPreviewBlur((prev) => !prev)}
                disabled={!selectedSampleId}
              >
                <Eye size={14} aria-hidden="true" />
                <span>{previewBlur ? "Show Clean RGB" : "Preview Blur Sev-3"}</span>
              </button>
              <Link to="/sensor-monitor" className="sf-btn-ghost">
                <span>Inspect BEV / IMU</span>
                <ArrowUpRight size={14} aria-hidden="true" />
              </Link>
            </div>
          </div>

          <div className={styles.mediaGrid}>
            <figure className={styles.mediaBox}>
              <figcaption className={styles.mediaCaption}>
                <span>RGB Stream {previewBlur ? "(Blurred Sev-3 Preview)" : "(Raw Unnormalized)"}</span>
                <span className="sf-badge" data-tone={previewBlur ? "degraded" : _tone(activeSensorMap.rgb?.state)}>
                  {previewBlur ? "PREVIEW FAULT" : activeSensorMap.rgb?.state || "LOADING"}
                </span>
              </figcaption>
              {rgbUrl && !rgbFailed ? (
                <img
                  className={styles.streamImg}
                  src={rgbUrl}
                  alt={`RGB stream for ${selectedSampleId}`}
                  onError={() => setRgbFailed(true)}
                />
              ) : (
                <div className={styles.emptyMedia}>
                  {rgbFailed ? "RGB preview unavailable for this sample." : "Waiting for sample selection..."}
                </div>
              )}
            </figure>

            <figure className={styles.mediaBox}>
              <figcaption className={styles.mediaCaption}>
                <span>Thermal IR (Pseudo-Colormap)</span>
                <span className="sf-badge" data-tone={_tone(activeSensorMap.thermal?.state)}>
                  {activeSensorMap.thermal?.state || "LOADING"}
                </span>
              </figcaption>
              {thermalUrl && !thermalFailed ? (
                <img
                  className={styles.streamImg}
                  src={thermalUrl}
                  alt={`Thermal IR stream for ${selectedSampleId}`}
                  onError={() => setThermalFailed(true)}
                />
              ) : (
                <div className={styles.emptyMedia}>
                  {thermalFailed ? "Thermal preview unavailable for this sample." : "Waiting for sample selection..."}
                </div>
              )}
            </figure>
          </div>
        </article>
      </section>

      {/* Scene Estimates + Uncertainty + Persisted Neon DB Trail */}
      <section className={`${styles.twoColGrid} sf-animate-stagger-3`}>
        <article className={`sf-card ${styles.fullWidthCard}`}>
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Calibrated Scene State &amp; Uncertainty Summary</h2>
              <p className={styles.cardNote}>
                {latestInference
                  ? `Run ${latestInference.run_id} · Provenance fields verified in DB: ${latestProvenance?.fields?.length || 0}`
                  : "Execute Run Calibrated Inference to view structured count-bucket probabilities."}
              </p>
            </div>
          </div>

          <UncertaintyPanel inference={latestInference} />

          {latestInference ? (
            <div className={styles.classGrid}>
              {Object.entries(sceneState).map(([cls, info]) => (
                <SceneStateCard key={cls} classNameLabel={cls} entry={info} />
              ))}
            </div>
          ) : null}

          {latestRecovery ? (
            <div className={styles.recoveryBox}>
              <strong>Recovery Simulation ({latestRecovery.sim_id}):</strong> {latestRecovery.faulty_sensor}{" "}
              {latestRecovery.fault_mode} outage [{latestRecovery.outage_start}, {latestRecovery.outage_end}) → recovered
              in <strong>{latestRecovery.recovered_steps ?? "N/A"}</strong> steps ({latestRecovery.total_latency_ms}{" "}
              ms)
            </div>
          ) : null}

          {latestInference ? (
            <details className={styles.devDrawer}>
              <summary className={styles.devSummary}>Raw Inference &amp; Provenance Payload (Developer JSON)</summary>
              <pre className={styles.devPre}>
                {JSON.stringify({ inference: latestInference, provenance: latestProvenance }, null, 2)}
              </pre>
            </details>
          ) : null}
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
                    <th>Audit</th>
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
                      <td>
                        <Link
                          to="/provenance"
                          className="sf-btn-ghost"
                          onClick={() => setSelectedRunId(r.run_id)}
                        >
                          <span>Audit</span>
                          <ArrowUpRight size={13} aria-hidden="true" />
                        </Link>
                      </td>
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
