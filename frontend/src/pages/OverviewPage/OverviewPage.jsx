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
  const frameInference = latestInference?.sample_id === selectedSampleId ? latestInference : null;
  const frameStatus = sensorStatusData?.sample_id === selectedSampleId ? sensorStatusData : null;
  const activeSensorMap = frameInference?.sensor_status || frameStatus?.sensor_status || {};
  const sceneState = frameInference?.scene_state || latestInference?.scene_state || {};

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
  const supportTier = frameInference?.support_tier || frameStatus?.support_tier || "pending";
  const decomp = latestInference?.uncertainty_decomposition || null;
  const uncertaintyNum = latestInference?.uncertainty_score != null ? Number(latestInference.uncertainty_score) : null;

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
          <span className="sf-eyebrow">Live Autonomous Perception Console</span>
          <h1 className={styles.title}>Multimodal Scene State &amp; Sensor Resilience</h1>
          <p className={styles.subtitle}>
            Audit physical stream health, fuse surviving modalities, quantify calibrated scene uncertainty, and enforce
            explicit abstention when evidence collapses.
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

      {/* Compact Interactive Judge Guide */}
      <div className={styles.guideBar} aria-label="Quick verification guide">
        <span className={styles.guideStep}>
          <strong>1. Baseline:</strong> Run calibrated scene prediction on {selectedSampleId || "current frame"}
        </span>
        <Link to="/failure-lab" className={styles.guideAction}>
          <span>2. Inject Sensor Fault →</span>
        </Link>
        <Link to="/recovery" className={styles.guideAction}>
          <span>3. Simulate Hysteresis Recovery →</span>
        </Link>
      </div>

      {(error || actionError) && (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{error || actionError}</span>
        </div>
      )}

      {/* Outcome-First Perception & Safety KPIs */}
      <section className={`${styles.kpiGrid} sf-animate-stagger-1`} aria-label="Perception safety status">
        <article className="sf-card">
          <div className={styles.kpiHead}>
            <span className="sf-data-label">Scene Verdict</span>
            <CheckCircle2 size={15} className={styles.accentTeal} aria-hidden="true" />
          </div>
          <div className={styles.kpiValue}>{latestInference?.decision || "AWAITING RUN"}</div>
          <div className={styles.kpiMeta}>
            {latestInference?.abstain_reason || (selectedSampleId ? `Frame: ${selectedSampleId}` : loading ? "Syncing..." : "Select sample")}
          </div>
        </article>

        <article className="sf-card">
          <div className={styles.kpiHead}>
            <span className="sf-data-label">Sensor Integrity</span>
            <Activity size={15} className={styles.accentBrass} aria-hidden="true" />
          </div>
          <div className={styles.kpiValue}>
            {availableCount} / {SENSOR_IDS.length} Eligible
          </div>
          <div className={styles.kpiMeta}>
            Support tier: {supportTier} · Drives indexed: {drives.length}
          </div>
        </article>

        <article className="sf-card">
          <div className={styles.kpiHead}>
            <span className="sf-data-label">Calibrated Entropy (H)</span>
            <Database size={15} className={styles.accentTeal} aria-hidden="true" />
          </div>
          <div className={styles.kpiValue}>{uncertaintyNum != null ? uncertaintyNum.toFixed(4) : "—"}</div>
          <div className={styles.kpiMeta}>
            {decomp?.cross_modal_conflict != null
              ? `JSD Conflict: ${Number(decomp.cross_modal_conflict).toFixed(3)} (${decomp.highest_conflict_sensor || "none"})`
              : `Logged runs: ${runs.length} (${dbInfo.mode || "db"})`}
          </div>
        </article>

        <article className="sf-card">
          <div className={styles.kpiHead}>
            <span className="sf-data-label">Model &amp; Latency</span>
            <Cpu size={15} className={styles.accentBlue} aria-hidden="true" />
          </div>
          <div className={styles.kpiValue}>
            {latestInference?.latency_ms != null ? `${latestInference.latency_ms} ms` : activeModel?.model_ref || "STANDBY"}
          </div>
          <div className={styles.kpiMeta}>
            {activeModel ? `${activeModel.model_ref} · ${health?.model_source || "local"}` : "Model in standby"}
          </div>
        </article>
      </section>

      {/* Quick Navigation Links Strip (Global Drive/Frame live in sticky header) */}
      <section className={`${styles.selectorRow} sf-animate-stagger-2`}>
        <div className={styles.selectorField}>
          <span className="sf-data-label">Current Replay Scope</span>
          <div className="sf-mono" style={{ fontSize: "0.75rem", color: "var(--sf-ink-soft)" }}>
            {selectedDriveId || "Awaiting drive"} · {selectedSampleId || "Awaiting frame"}
          </div>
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
                  {supportTier}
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
                  ? latestProvenance?.run_id === latestInference.run_id
                    ? `Run ${latestInference.run_id} · Provenance fields verified in DB: ${latestProvenance.fields?.length || 0}`
                    : `Run ${latestInference.run_id} · Support tier: ${latestInference.support_tier}`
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
