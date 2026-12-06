import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  CameraOff,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Database,
  Eye,
  Play,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Waves,
} from "lucide-react";

import { getSamplePreviewUrl } from "../../api/samples.js";
import { GateAllocationPanel } from "../../components/GateAllocationPanel/GateAllocationPanel.jsx";
import { IntegrityMeter } from "../../components/IntegrityMeter/IntegrityMeter.jsx";
import { ReconstructionEvidencePanel } from "../../components/ReconstructionEvidencePanel/ReconstructionEvidencePanel.jsx";
import { SceneStateCard } from "../../components/SceneStateCard/SceneStateCard.jsx";
import { SensorConstellation } from "../../components/SensorConstellation/SensorConstellation.jsx";
import { SituationSummaryCard } from "../../components/SituationSummaryCard/SituationSummaryCard.jsx";
import { UncertaintyPanel } from "../../components/UncertaintyPanel/UncertaintyPanel.jsx";
import { useInfera } from "../../state/InferaContext.jsx";
import styles from "./OverviewPage.module.css";

const RUNS_PER_PAGE = 5;

function _tone(state) {
  const s = String(state || "").toUpperCase();
  if (s === "HEALTHY" || s === "OBSERVED" || s === "ESTIMATE" || s === "REVALIDATED") return "healthy";
  if (s === "RECOVERING" || s === "DEGRADED" || s === "INFERRED") return "inferred";
  if (s === "ABSTAIN" || s === "MALFORMED" || s === "UNSYNCED" || s === "STALE") return "abstained";
  return "unknown";
}

export function OverviewPage() {
  const {
    health,
    domainConfig,
    drives,
    runs,
    selectedSampleId,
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
    setSelectedRunId,
  } = useInfera();

  const sensorIds = domainConfig.sensorOrder;
  const [focusedSensor, setFocusedSensor] = useState(() => sensorIds[0] || "rgb");
  const [previewBlur, setPreviewBlur] = useState(false);
  const [activeScenario, setActiveScenario] = useState(null);
  const [activeAnalyticsTab, setActiveAnalyticsTab] = useState("predictions");
  const [runsPage, setRunsPage] = useState(1);
  const [rgbFailed, setRgbFailed] = useState(false);
  const [thermalFailed, setThermalFailed] = useState(false);

  const effectiveFocused = sensorIds.includes(focusedSensor) ? focusedSensor : sensorIds[0] || "";
  const frameInference = latestInference?.sample_id === selectedSampleId ? latestInference : null;
  const activeSensorMap = frameInference?.sensor_status || sensorStatusData?.sensor_status || {};
  const availableCount = Object.values(activeSensorMap).filter((v) => v?.available).length;
  const supportTier = frameInference?.support_tier || sensorStatusData?.support_tier || "unknown";
  const activeModel = health?.active_model;
  const dbInfo = health?.database || {};
  const uncertaintyNum = latestInference?.uncertainty_score != null ? Number(latestInference.uncertainty_score) : null;
  const decomp = latestInference?.uncertainty_decomposition;
  const sceneState = latestInference?.scene_state || {};

  const constellationSensors = sensorIds.map((sid) => ({
    id: sid,
    label: domainConfig.getSensorShortLabel(sid),
    viewer_type: domainConfig.sensorViewers[sid],
    color: domainConfig.getSensorColor(sid),
    state: activeSensorMap[sid]?.state || "UNKNOWN",
    available: Boolean(activeSensorMap[sid]?.available),
  }));

  const isRgbOffline = Boolean(
    frameInference && (!activeSensorMap.rgb?.available || activeScenario === "rgb_off" || activeScenario === "blur_rgb"),
  );
  const isThermalOffline = Boolean(
    activeScenario === "blackout" || (frameInference && !activeSensorMap.thermal?.available),
  );
  const rgbUrl = selectedSampleId
    ? getSamplePreviewUrl(
        selectedSampleId,
        "rgb",
        previewBlur || activeScenario === "blur_rgb" ? { corruptionType: "blur", severity: 3 } : {},
      )
    : "";
  const thermalUrl = selectedSampleId ? getSamplePreviewUrl(selectedSampleId, "thermal") : "";

  useEffect(() => {
    setRgbFailed(false);
  }, [rgbUrl]);

  useEffect(() => {
    setThermalFailed(false);
  }, [thermalUrl]);

  const totalRunPages = Math.max(1, Math.ceil(runs.length / RUNS_PER_PAGE));
  const safeRunsPage = Math.min(runsPage, totalRunPages);
  const pageStart = (safeRunsPage - 1) * RUNS_PER_PAGE;
  const visibleRuns = runs.slice(pageStart, pageStart + RUNS_PER_PAGE);

  useEffect(() => {
    if (runsPage > totalRunPages) {
      setRunsPage(totalRunPages);
    }
  }, [runsPage, totalRunPages]);

  const runDemoScenario = async (scenarioKey, payload) => {
    setActiveScenario(scenarioKey);
    if (scenarioKey === "blur_rgb") {
      setPreviewBlur(true);
    } else if (scenarioKey === "normal" || scenarioKey === "restore") {
      setPreviewBlur(false);
    }
    setRunsPage(1);
    await executeInference({ mode: "accuracy_first", ...payload });
  };

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">Live AI Situation &amp; Missing-Sensor Reconstruction</span>
          <h1 className={styles.title}>Multimodal Scene State &amp; Sensor Resilience</h1>
          <p className={styles.subtitle}>
            Maintain clear operational situational awareness even when sensors fail: INFERA detects degraded feeds,
            reconstructs missing evidence from surviving streams and history, quantifies uncertainty, and revalidates
            upon sensor recovery.
          </p>
        </div>

        <div className={styles.headerActions}>
          <button
            type="button"
            className="sf-btn-primary"
            onClick={() => void runDemoScenario("normal", {})}
            disabled={!selectedSampleId || inferring || !health?.model_ready}
          >
            <Play size={15} aria-hidden="true" />
            <span>{inferring ? "Running Inference..." : "Run Calibrated Inference"}</span>
          </button>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() =>
              void runDemoScenario("blackout", {
                requested_availability_mask: Object.fromEntries(sensorIds.map((s) => [s, false])),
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
          <Link to="/sensor-monitor" className="sf-btn-ghost">
            <span>
              {domainConfig.isDefaultCmht
                ? "Open 6-Stream Monitor"
                : `Open ${sensorIds.length}-Stream Monitor`}
            </span>
            <ArrowUpRight size={14} aria-hidden="true" />
          </Link>
        </div>
      </div>

      {/* Interactive Failure & Recovery Workflow Strip */}
      <section className={styles.demoBar} aria-label="Interactive failure and recovery scenarios">
        <div className={styles.demoLabel}>
          <Sparkles size={13} className={styles.accentTeal} aria-hidden="true" />
          <span>Interactive Failure &amp; Recovery Scenarios:</span>
        </div>
        <div className={styles.demoBtns}>
          {domainConfig.isDefaultCmht ? (
            <>
              <button
                type="button"
                className={activeScenario === "normal" ? styles.demoChipActive : styles.demoChip}
                disabled={!selectedSampleId || inferring || !health?.model_ready}
                onClick={() => void runDemoScenario("normal", {})}
              >
                <Eye size={13} aria-hidden="true" />
                <span>1. Normal (All Healthy)</span>
              </button>
              <button
                type="button"
                className={activeScenario === "rgb_off" ? styles.demoChipActive : styles.demoChip}
                disabled={!selectedSampleId || inferring || !health?.model_ready}
                onClick={() => void runDemoScenario("rgb_off", { failure_mask: { rgb: true } })}
              >
                <CameraOff size={13} aria-hidden="true" />
                <span>2. Disconnect Camera (RGB)</span>
              </button>
              <button
                type="button"
                className={activeScenario === "blur_rgb" ? styles.demoChipActive : styles.demoChip}
                disabled={!selectedSampleId || inferring || !health?.model_ready}
                onClick={() =>
                  void runDemoScenario("blur_rgb", {
                    corruption_preset: { rgb: { type: "blur", severity: 3 } },
                  })
                }
              >
                <Waves size={13} aria-hidden="true" />
                <span>3. Degrade RGB (Blur Sev-3)</span>
              </button>
              <button
                type="button"
                className={activeScenario === "lidar_off" ? styles.demoChipActive : styles.demoChip}
                disabled={!selectedSampleId || inferring || !health?.model_ready}
                onClick={() => void runDemoScenario("lidar_off", { failure_mask: { lidar: true } })}
              >
                <AlertTriangle size={13} aria-hidden="true" />
                <span>4. Fail LiDAR 3D</span>
              </button>
              <button
                type="button"
                className={activeScenario === "blackout" ? styles.demoChipActive : styles.demoChip}
                disabled={!selectedSampleId || inferring || !health?.model_ready}
                onClick={() =>
                  void runDemoScenario("blackout", {
                    requested_availability_mask: Object.fromEntries(sensorIds.map((s) => [s, false])),
                    compare_baseline: false,
                  })
                }
              >
                <ShieldAlert size={13} aria-hidden="true" />
                <span>5. Total Blackout (ABSTAIN)</span>
              </button>
              <button
                type="button"
                className={activeScenario === "restore" ? styles.demoChipActive : styles.demoChip}
                disabled={!selectedSampleId || inferring || !health?.model_ready}
                onClick={() => void runDemoScenario("restore", { failure_mask: {} })}
              >
                <RotateCcw size={13} aria-hidden="true" />
                <span>6. Restore &amp; Revalidate</span>
              </button>
            </>
          ) : (
            <>
              {domainConfig.overviewScenarios.map((sc) => (
                <button
                  key={sc.id}
                  type="button"
                  className={activeScenario === sc.id ? styles.demoChipActive : styles.demoChip}
                  disabled={!selectedSampleId || inferring || !health?.model_ready}
                  onClick={() =>
                    void runDemoScenario(sc.id, {
                      ...(sc.availability_mask ? { requested_availability_mask: sc.availability_mask } : {}),
                      ...(sc.corruption_preset ? { corruption_preset: sc.corruption_preset } : {}),
                    })
                  }
                >
                  <span>{sc.label}</span>
                </button>
              ))}
              <button
                type="button"
                className={activeScenario === "restore" ? styles.demoChipActive : styles.demoChip}
                disabled={!selectedSampleId || inferring || !health?.model_ready}
                onClick={() => void runDemoScenario("restore", { failure_mask: {} })}
              >
                <RotateCcw size={13} aria-hidden="true" />
                <span>Restore &amp; Revalidate</span>
              </button>
            </>
          )}
        </div>
      </section>

      {(error || actionError) && (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{error || actionError}</span>
        </div>
      )}

      {/* Primary Situation Summary & per-modality state badges */}
      <SituationSummaryCard
        inference={frameInference || latestInference}
        sensorStatusMap={activeSensorMap}
        sampleId={selectedSampleId}
      />

      {/* TIER 2 (SECONDARY): Perception Safety KPIs */}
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
            {availableCount} / {sensorIds.length} Eligible
          </div>
          <div className={styles.kpiMeta}>
            Support tier: {supportTier} · {domainConfig.terminology.sequence_label_plural || "Sequences"} indexed: {drives.length}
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

      {/* TIER 3 (DYNAMIC): Reconstructed Missing-Sensor Evidence & Revalidation Proof (only shows during/after faults) */}
      <ReconstructionEvidencePanel inference={frameInference || latestInference} />

      {/* TIER 4 (COMPACT VISUAL ROW): Network Topology + Integrity alongside Optical & Thermal Camera Shards */}
      <section className={`${styles.constellationGrid} sf-animate-stagger-2`}>
        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Live Multimodal Network Topology</h2>
              <p className={styles.cardNote}>
                Support Tier: <strong className={styles.accentTeal}>{supportTier}</strong> · Focused: {effectiveFocused}
              </p>
            </div>
            <IntegrityMeter armed={availableCount} total={sensorIds.length} />
          </div>
          <SensorConstellation
            sensors={constellationSensors}
            focused={effectiveFocused}
            onNodeClick={(id) => setFocusedSensor(id)}
            legendNote={
              domainConfig.isDefaultCmht
                ? "Click any node to focus telemetry · Detailed 6-stream synchrony in 6-Stream Monitor"
                : `Click any node to focus telemetry · Detailed ${sensorIds.length}-stream synchrony in Monitor`
            }
          />
        </article>

        {domainConfig.isDefaultCmht ? (
          <article className="sf-card">
            <div className={styles.cardHead}>
              <div>
                <h2 className={styles.cardTitle}>Live Held-Out Camera &amp; Thermal Shards</h2>
                <p className={styles.cardNote}>Co-registered optical &amp; infrared views for active frame</p>
              </div>
              <button
                type="button"
                className="sf-btn-ghost"
                onClick={() => setPreviewBlur((prev) => !prev)}
                disabled={!selectedSampleId}
              >
                <Eye size={14} aria-hidden="true" />
                <span>{previewBlur ? "Show Clean RGB" : "Preview Blur Sev-3"}</span>
              </button>
            </div>

            <div className={styles.mediaGrid}>
              <figure className={styles.mediaBox}>
                <figcaption className={styles.mediaCaption}>
                  <span>
                    RGB Stream {isRgbOffline ? "(Offline / Impaired)" : previewBlur ? "(Blurred Sev-3 Preview)" : "(Direct)"}
                  </span>
                  <span className="sf-badge" data-tone={previewBlur ? "degraded" : _tone(activeSensorMap.rgb?.state)}>
                    {previewBlur ? "PREVIEW FAULT" : activeSensorMap.rgb?.state || "LOADING"}
                  </span>
                </figcaption>
                {activeScenario === "rgb_off" || (frameInference && !activeSensorMap.rgb?.available) ? (
                  <div className={styles.emptyMedia}>
                    <CameraOff size={20} style={{ opacity: 0.65 }} aria-hidden="true" />
                    <span>RGB disconnected — missing scene activity reconstructed from surviving streams.</span>
                  </div>
                ) : rgbUrl && !rgbFailed ? (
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
                  <span>Thermal IR {isThermalOffline ? "(Offline / Impaired)" : "(Pseudo-Colormap)"}</span>
                  <span className="sf-badge" data-tone={_tone(activeSensorMap.thermal?.state)}>
                    {activeSensorMap.thermal?.state || "LOADING"}
                  </span>
                </figcaption>
                {activeScenario === "blackout" || (frameInference && !activeSensorMap.thermal?.available) ? (
                  <div className={styles.emptyMedia}>
                    <CameraOff size={20} style={{ opacity: 0.65 }} aria-hidden="true" />
                    <span>Thermal IR offline — stream unavailable for current frame scenario.</span>
                  </div>
                ) : thermalUrl && !thermalFailed ? (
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
        ) : (
          <article className="sf-card">
            <div className={styles.cardHead}>
              <div>
                <h2 className={styles.cardTitle}>Live Visual &amp; Telemetry Shards</h2>
                <p className={styles.cardNote}>
                  Domain: {domainConfig.displayName} · Active {domainConfig.terminology.sample_label || "Sample"}
                </p>
              </div>
            </div>
            {domainConfig.sensors.filter((s) => s.viewer_type === "image_2d").length > 0 ? (
              <div className={styles.mediaGrid}>
                {domainConfig.sensors
                  .filter((s) => s.viewer_type === "image_2d")
                  .slice(0, 2)
                  .map((spec) => {
                    const imgUrl = selectedSampleId ? getSamplePreviewUrl(selectedSampleId, spec.sensor_id, {}) : "";
                    const st = activeSensorMap[spec.sensor_id];
                    return (
                      <figure key={spec.sensor_id} className={styles.mediaBox}>
                        <figcaption className={styles.mediaCaption}>
                          <span>{spec.display_name}</span>
                          <span className="sf-badge" data-tone={_tone(st?.state)}>
                            {st?.state || "LOADING"}
                          </span>
                        </figcaption>
                        {imgUrl ? (
                          <img className={styles.streamImg} src={imgUrl} alt={`${spec.display_name} stream`} />
                        ) : (
                          <div className={styles.emptyMedia}>Waiting for sample selection...</div>
                        )}
                      </figure>
                    );
                  })}
              </div>
            ) : (
              <div className={styles.emptyMedia}>
                Inspect {sensorIds.length} telemetry streams in{" "}
                <Link to="/sensor-monitor">Telemetry Monitor</Link>.
              </div>
            )}
          </article>
        )}
      </section>

      {/* TIER 5 (TABBED ANALYTICS + PAGINATED RUN TRAIL): Zero infinite vertical stacking */}
      <section className={`${styles.analyticsRow} sf-animate-stagger-3`}>
        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Calibrated Scene State &amp; Fusion Gates</h2>
              <p className={styles.cardNote}>
                {latestInference
                  ? latestProvenance?.run_id === latestInference.run_id
                    ? `Run ${latestInference.run_id} · Provenance fields verified: ${latestProvenance.fields?.length || 0}`
                    : `Run ${latestInference.run_id} · Support tier: ${latestInference.support_tier}`
                  : "Trigger Run Calibrated Inference to inspect count probabilities & gate allocations."}
              </p>
            </div>
            {latestInference ? (
              <div className={styles.tabGroup} role="tablist" aria-label="Scene analytics views">
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeAnalyticsTab === "predictions"}
                  className={activeAnalyticsTab === "predictions" ? styles.tabBtnActive : styles.tabBtn}
                  onClick={() => setActiveAnalyticsTab("predictions")}
                >
                  Predictions &amp; Uncertainty
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={activeAnalyticsTab === "gates"}
                  className={activeAnalyticsTab === "gates" ? styles.tabBtnActive : styles.tabBtn}
                  onClick={() => setActiveAnalyticsTab("gates")}
                >
                  Fusion Gates (α_m)
                </button>
              </div>
            ) : null}
          </div>

          {activeAnalyticsTab === "gates" && latestInference ? (
            <GateAllocationPanel
              sensorStatus={latestInference.sensor_status}
              baselineSensorStatus={latestInference.baseline?.sensor_status || null}
            />
          ) : (
            <>
              <UncertaintyPanel inference={latestInference} />
              {latestInference ? (
                <div className={styles.classGrid}>
                  {Object.entries(sceneState).map(([cls, info]) => (
                    <SceneStateCard key={cls} classNameLabel={cls} entry={info} />
                  ))}
                </div>
              ) : null}
            </>
          )}

          {latestRecovery ? (
            <div className={styles.recoveryBox}>
              <strong>Recovery Simulation ({latestRecovery.sim_id}):</strong> {latestRecovery.faulty_sensor}{" "}
              {latestRecovery.fault_mode} outage [{latestRecovery.outage_start}, {latestRecovery.outage_end}) → recovered
              in <strong>{latestRecovery.recovered_steps ?? "N/A"}</strong> steps ({latestRecovery.total_latency_ms}{" "}
              ms)
              {latestRecovery.revalidation_summary?.revalidated
                ? ` · Revalidated (${Math.round(Number(latestRecovery.revalidation_summary.mean_agreement ?? 0) * 100)}% agreement)`
                : ""}
            </div>
          ) : null}
        </article>

        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Persisted Database Run Trail</h2>
              <p className={styles.cardNote}>
                Stored in {dbInfo.mode === "postgres" ? "PostgreSQL" : dbInfo.mode || "database"} ({runs.length} total runs)
              </p>
            </div>
            {runs.length > RUNS_PER_PAGE ? (
              <div className={styles.pager} aria-label="Run trail pagination">
                <button
                  type="button"
                  className={styles.pagerBtn}
                  aria-label="Previous runs page"
                  disabled={safeRunsPage <= 1}
                  onClick={() => setRunsPage((p) => Math.max(1, p - 1))}
                >
                  <ChevronLeft size={14} aria-hidden="true" />
                </button>
                <span className={styles.pagerInfo}>
                  Page {safeRunsPage} / {totalRunPages}
                </span>
                <button
                  type="button"
                  className={styles.pagerBtn}
                  aria-label="Next runs page"
                  disabled={safeRunsPage >= totalRunPages}
                  onClick={() => setRunsPage((p) => Math.min(totalRunPages, p + 1))}
                >
                  <ChevronRight size={14} aria-hidden="true" />
                </button>
              </div>
            ) : null}
          </div>

          {runs.length === 0 ? (
            <div className={styles.emptyPanel}>No persisted inference runs yet — trigger one to populate DB.</div>
          ) : (
            <div className="sf-table-wrap">
              <table className="sf-table">
                <thead>
                  <tr>
                    <th>Run ID</th>
                    <th>Frame</th>
                    <th>Decision</th>
                    <th>Entropy</th>
                    <th>Audit</th>
                  </tr>
                </thead>
                <tbody>
                  {visibleRuns.map((r) => (
                    <tr key={r.run_id}>
                      <td className="sf-mono">{r.run_id}</td>
                      <td className="sf-mono">{r.sample_id}</td>
                      <td>
                        <span className="sf-badge" data-tone={_tone(r.decision)}>
                          {r.decision}
                        </span>
                      </td>
                      <td className="sf-mono">{Number(r.uncertainty_score).toFixed(3)}</td>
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

      {/* Expandable Technical Methodology & Operating Boundary Note */}
      <details className={styles.techDetails}>
        <summary className={styles.techSummary}>
          Technical Details: Encoders, Cross-Modal Reconstruction Math &amp; Operating Boundaries
        </summary>
        <div className={styles.techBody}>
          <div>
            <strong>1. Modality Encoders &amp; Pre-Norm Health Gate:</strong> Six neural branches (RGB CNN/MobileNet/ResNet,
            1-channel Thermal IR, LiDAR 3D PointSetEncoder, Radar PointSetEncoder, 1D-Conv IMU, Kinematic GPS) gated prior to fusion by
            Laplacian sharpness, contrast, finite checks, freeze-vs-motion guards, and 150 ms sync windows.
          </div>
          <div>
            <strong>2. Cross-Modal Reconstructor &amp; Historical Decay:</strong> When a stream disconnects or degrades, missing 2×2 spatial activity,
            3-band range occupancy, and presence priors are estimated from surviving streams weighted by gate importance and physical coupling
            plus exponentially decayed prior frames (exp(-Δt/4.0), attenuated under sudden scene change).
          </div>
          <div>
            <strong>3. Uncertainty, Recovery &amp; Revalidation:</strong> Outputs apply temperature scaling, normalized Shannon entropy (H),
            and cross-modal JSD divergence, abstaining safely when evidence fails. On re-entry, K-step hysteresis compares incoming physical streams
            against previous reconstructions (<strong>REVALIDATED</strong>) and adjusts reconstruction gain.
          </div>
        </div>
      </details>
    </div>
  );
}
