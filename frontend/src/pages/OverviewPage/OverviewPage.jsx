import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  CameraOff,
  CheckCircle2,
  Cpu,
  Database,
  Download,
  Eye,
  Play,
  RotateCcw,
  ShieldAlert,
  Sparkles,
  Waves,
} from "lucide-react";

import { downloadProjectReportPdf } from "../../api/evaluation.js";
import { getSamplePreviewUrl } from "../../api/samples.js";
import { GateAllocationPanel } from "../../components/GateAllocationPanel/GateAllocationPanel.jsx";
import { IntegrityMeter } from "../../components/IntegrityMeter/IntegrityMeter.jsx";
import { ReconstructionEvidencePanel } from "../../components/ReconstructionEvidencePanel/ReconstructionEvidencePanel.jsx";
import { SceneStateCard } from "../../components/SceneStateCard/SceneStateCard.jsx";
import { SensorConstellation } from "../../components/SensorConstellation/SensorConstellation.jsx";
import { SensorStatusCard } from "../../components/SensorStatusCard/SensorStatusCard.jsx";
import { SituationSummaryCard } from "../../components/SituationSummaryCard/SituationSummaryCard.jsx";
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
    runs,
    selectedDriveId,
    selectedSampleId,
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
  const [activeScenario, setActiveScenario] = useState("idle");
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [pdfError, setPdfError] = useState(null);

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

  const isRgbOffline = Boolean(
    frameInference && (!activeSensorMap.rgb?.available || activeScenario === "rgb_off" || activeScenario === "blur_rgb"),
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

  const runDemoScenario = async (scenarioKey, payload) => {
    setActiveScenario(scenarioKey);
    if (scenarioKey === "blur_rgb") {
      setPreviewBlur(true);
    } else if (scenarioKey === "normal" || scenarioKey === "restore") {
      setPreviewBlur(false);
    }
    await executeInference({ mode: "accuracy_first", ...payload });
  };

  const handleDownloadPdf = async () => {
    setDownloadingPdf(true);
    setPdfError(null);
    try {
      await downloadProjectReportPdf({
        sampleId: selectedSampleId,
        runId: latestInference?.run_id,
        simId: latestRecovery?.sim_id,
      });
    } catch (err) {
      setPdfError(err?.message || "Failed generating PDF project report.");
    } finally {
      setDownloadingPdf(false);
    }
  };

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">Live AI Situation &amp; Missing-Sensor Reconstruction</span>
          <h1 className={styles.title}>Multimodal Scene State &amp; Sensor Resilience</h1>
          <p className={styles.subtitle}>
            Understand the environment in plain language even when sensors fail: INFERA detects degraded feeds,
            reconstructs missing evidence from surviving streams and history, quantifies uncertainty, and revalidates
            upon sensor recovery.
          </p>
        </div>
        <div className={styles.headerActions}>
          <button
            type="button"
            className="sf-btn-primary"
            onClick={() => void runDemoScenario("normal", { mode: "accuracy_first" })}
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
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() => void handleDownloadPdf()}
            disabled={!health?.api_ready || downloadingPdf}
          >
            <Download size={15} aria-hidden="true" />
            <span>{downloadingPdf ? "Building PDF..." : "Export Report (PDF)"}</span>
          </button>
        </div>
      </div>

      {/* 2-Minute Live Judge Demonstration Workflow Strip */}
      <section className={styles.demoBar} aria-label="2-minute interactive judge sensor failure demonstration">
        <div className={styles.demoLabel}>
          <Sparkles size={13} className={styles.accentTeal} aria-hidden="true" />
          <span>2-Min Live Failure &amp; Recovery Demo:</span>
        </div>
        <div className={styles.demoBtns}>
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
                requested_availability_mask: Object.fromEntries(SENSOR_IDS.map((s) => [s, false])),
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
        </div>
      </section>

      {(error || actionError || pdfError) && (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{error || actionError || pdfError}</span>
        </div>
      )}

      {/* TIER 1 (PRIMARY): Prominent Plain-English AI Situation Summary */}
      <SituationSummaryCard
        inference={frameInference || latestInference}
        sensorStatusMap={activeSensorMap}
        sampleId={selectedSampleId}
      />

      {/* TIER 2 (SECONDARY): Perception Safety KPIs + Live Topology & Modality Health */}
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

      {/* TIER 3 (SUPPORTING): Reconstructed Missing-Sensor Evidence & Revalidation Proof */}
      <ReconstructionEvidencePanel inference={frameInference || latestInference} />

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
          <Link to="/failure-lab" className="sf-btn-ghost">
            <span>Failure Lab</span>
            <ArrowUpRight size={14} aria-hidden="true" />
          </Link>
          <Link to="/recovery" className="sf-btn-ghost">
            <span>Recovery Clip</span>
            <ArrowUpRight size={14} aria-hidden="true" />
          </Link>
          <Link to="/profiles" className="sf-btn-ghost">
            <span>Dataset Profiles</span>
            <ArrowUpRight size={14} aria-hidden="true" />
          </Link>
        </div>
      </section>

      {/* TIER 4 (ANALYTICAL): Network Topology + Modality Reliability + Gate Redistribution */}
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
            legendNote="Live telemetry states + fault masks · click any sensor to inspect"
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
              <p className={styles.cardNote}>Synchronized camera frames decoded directly from multi-sensor telemetry</p>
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
                <span>
                  RGB Stream {isRgbOffline ? "(Offline / Impaired)" : previewBlur ? "(Blurred Sev-3 Preview)" : "(Unmodified)"}
                </span>
                <span className="sf-badge" data-tone={previewBlur ? "degraded" : _tone(activeSensorMap.rgb?.state)}>
                  {previewBlur ? "PREVIEW FAULT" : activeSensorMap.rgb?.state || "LOADING"}
                </span>
              </figcaption>
              {activeScenario === "rgb_off" || (frameInference && !activeSensorMap.rgb?.available) ? (
                <div className={styles.emptyMedia}>
                  <CameraOff size={20} style={{ opacity: 0.65 }} aria-hidden="true" />
                  <span>RGB disconnected — missing scene activity reconstructed via surviving streams above.</span>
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

      {/* Gate Allocation Comparison (if Baseline Diff Available) + Scene Estimates + Uncertainty */}
      <section className={`${styles.twoColGrid} sf-animate-stagger-3`}>
        {latestInference ? (
          <article className={`sf-card ${styles.fullWidthCard}`}>
            <div className={styles.cardHead}>
              <div>
                <h2 className={styles.cardTitle}>Surviving Modality Gate Redistribution (α_m)</h2>
                <p className={styles.cardNote}>
                  {latestInference.baseline
                    ? "Baseline clean fusion weights vs. surviving fault-adapted fusion weights"
                    : "Current normalized reliability-weighted fusion contribution per modality"}
                </p>
              </div>
            </div>
            <GateAllocationPanel
              sensorStatus={latestInference.sensor_status}
              baselineSensorStatus={latestInference.baseline?.sensor_status || null}
            />
          </article>
        ) : null}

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
              {latestRecovery.revalidation_summary?.revalidated
                ? ` · Revalidated (${Math.round(Number(latestRecovery.revalidation_summary.mean_agreement ?? 0) * 100)}% agreement)`
                : ""}
            </div>
          ) : null}
        </article>

        <article className={`sf-card ${styles.fullWidthCard}`}>
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Persisted Database Run Trail</h2>
              <p className={styles.cardNote}>
                Recent perception predictions persisted in {dbInfo.mode === "postgres" ? "PostgreSQL" : dbInfo.mode || "database"}
              </p>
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

      {/* TIER 5 (ADVANCED): Expandable Technical Methodology & Architecture Notes */}
      <details className={styles.techDetails}>
        <summary className={styles.techSummary}>
          Technical Details: Encoders, Cross-Modal Reconstruction Math &amp; Hardware Boundary Disclosure
        </summary>
        <div className={styles.techBody}>
          <div>
            <strong>1. Modality Encoders &amp; Pre-Norm Health Gate:</strong> Six dedicated neural branches (RGB CNN/MobileNet/ResNet,
            1-channel Thermal IR, LiDAR 3D PointSetEncoder, Radar PointSetEncoder, 1D-Conv IMU, Kinematic GPS) gated prior to fusion by
            Laplacian sharpness, contrast, finite-value checks, bit-identical freeze detection against moving GPS/IMU, and 150 ms sync alignment.
          </div>
          <div>
            <strong>2. Cross-Modal Reconstructor &amp; Historical Decay:</strong> When a stream disconnects or degrades, missing 2×2 spatial activity,
            3-band range occupancy, and presence priors are estimated dynamically from surviving modalities weighted by gate importance and physical coupling
            plus exponentially decayed prior frames (exp(-Δt/4.0), attenuated under sudden scene change).
          </div>
          <div>
            <strong>3. Uncertainty, Recovery &amp; Simulation Disclosure:</strong> Predictions apply temperature scaling, normalized Shannon entropy (H),
            and ensemble BALD/JSD disagreement, abstaining safely when evidence fails. On re-entry, K=4 hysteresis compares incoming physical streams
            against previous reconstructions (<strong>REVALIDATED</strong>) and adjusts reconstruction gain. Inputs use verified held-out multi-sensor drive shards cleanly
            separated from model training.
          </div>
        </div>
      </details>
    </div>
  );
}
