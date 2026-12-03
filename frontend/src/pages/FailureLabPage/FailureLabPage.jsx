import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  ArrowUpRight,
  RotateCcw,
  ShieldAlert,
  Sliders,
} from "lucide-react";

import { getSamplePreviewUrl } from "../../api/samples.js";
import { EvidenceBadge } from "../../components/EvidenceBadge/EvidenceBadge.jsx";
import { GateAllocationPanel } from "../../components/GateAllocationPanel/GateAllocationPanel.jsx";
import { IntegrityMeter } from "../../components/IntegrityMeter/IntegrityMeter.jsx";
import { ReconstructionEvidencePanel } from "../../components/ReconstructionEvidencePanel/ReconstructionEvidencePanel.jsx";
import { SensorConstellation } from "../../components/SensorConstellation/SensorConstellation.jsx";
import { SituationSummaryCard } from "../../components/SituationSummaryCard/SituationSummaryCard.jsx";
import { useInfera } from "../../state/InferaContext.jsx";
import {
  SENSOR_IDS,
  SENSOR_LABELS,
  SENSOR_SHORT_LABELS,
  normalizeSensorState,
  sensorCssVar,
} from "../../utils/sensorState.js";
import styles from "./FailureLabPage.module.css";

const QUICK_MASK_LABELS = {
  all_six: "All 6 On",
  core_three_only: "Core-3 Only",
  drop_rgb: "Drop RGB",
  drop_lidar: "Drop LiDAR",
  thermal_radar_only: "Thermal + Radar",
  zero_evidence_abstain: "Zero-Evidence (All Off)",
};

const DEFAULT_QUICK_MASKS = {
  all_six: Object.fromEntries(SENSOR_IDS.map((s) => [s, true])),
  core_three_only: Object.fromEntries(SENSOR_IDS.map((s) => [s, ["rgb", "thermal", "lidar"].includes(s)])),
  drop_rgb: Object.fromEntries(SENSOR_IDS.map((s) => [s, s !== "rgb"])),
  drop_lidar: Object.fromEntries(SENSOR_IDS.map((s) => [s, s !== "lidar"])),
  thermal_radar_only: Object.fromEntries(SENSOR_IDS.map((s) => [s, ["thermal", "radar_cmht"].includes(s)])),
  zero_evidence_abstain: Object.fromEntries(SENSOR_IDS.map((s) => [s, false])),
};

function _initialCorruptions() {
  return Object.fromEntries(SENSOR_IDS.map((s) => [s, { type: "none", severity: 2 }]));
}

function _formatDelta(val, digits = 3) {
  const n = Number(val);
  if (Number.isNaN(n)) return "—";
  const sign = n > 0 ? "+" : "";
  return `${sign}${n.toFixed(digits)}`;
}

export function FailureLabPage() {
  const {
    health,
    presets,
    drives,
    samples,
    selectedDriveId,
    setSelectedDriveId,
    selectedSampleId,
    setSelectedSampleId,
    sensorStatusData,
    latestInference,
    inferring,
    error,
    actionError,
    executeInference,
  } = useInfera();

  const [disabledSensors, setDisabledSensors] = useState([]);
  const [corruptions, setCorruptions] = useState(_initialCorruptions);
  const [mode, setMode] = useState("accuracy_first");
  const [seed, setSeed] = useState(42);
  const [comparisonRun, setComparisonRun] = useState(() =>
    latestInference?.baseline && latestInference?.sample_id === selectedSampleId ? latestInference : null,
  );
  const [isDirty, setIsDirty] = useState(false);
  const [thumbFailed, setThumbFailed] = useState({ rgb: false, thermal: false });
  const prevSampleIdRef = useRef(selectedSampleId);

  useEffect(() => {
    setThumbFailed({ rgb: false, thermal: false });
  }, [selectedSampleId, corruptions, seed]);

  useEffect(() => {
    if (prevSampleIdRef.current !== selectedSampleId) {
      prevSampleIdRef.current = selectedSampleId;
      setComparisonRun(null);
      setIsDirty(false);
    }
  }, [selectedSampleId]);

  const corruptionCatalog = presets?.corruption_presets || {};
  const hasPresets = Object.keys(corruptionCatalog).length > 0;
  const severities = presets?.severity_levels || [1, 2, 3];
  const quickMasks = presets?.quick_masks || DEFAULT_QUICK_MASKS;

  const activeCorruptionPayload = {};
  for (const sid of SENSOR_IDS) {
    const spec = corruptions[sid];
    if (!disabledSensors.includes(sid) && spec?.type && spec.type !== "none") {
      activeCorruptionPayload[sid] = { type: spec.type, severity: Number(spec.severity || 2) };
    }
  }
  const activeCorruptionKeys = Object.keys(activeCorruptionPayload);
  const hasFault = disabledSensors.length > 0 || activeCorruptionKeys.length > 0;

  const markModified = () => {
    if (comparisonRun) setIsDirty(true);
  };

  const toggleSensor = (sid) => {
    setDisabledSensors((prev) => (prev.includes(sid) ? prev.filter((x) => x !== sid) : [...prev, sid]));
    markModified();
  };

  const applyQuickMask = (maskObj) => {
    const nextOff = SENSOR_IDS.filter((sid) => !maskObj?.[sid]);
    setDisabledSensors(nextOff);
    markModified();
  };

  const updateCorruption = (sid, patch) => {
    setCorruptions((prev) => ({
      ...prev,
      [sid]: { ...prev[sid], ...patch },
    }));
    markModified();
  };

  const resetAllFaults = () => {
    setDisabledSensors([]);
    setCorruptions(_initialCorruptions());
    setComparisonRun(null);
    setIsDirty(false);
  };

  const runCounterfactual = async (overrideReq = null, overrideCorr = null) => {
    if (!selectedSampleId || inferring || !health?.model_ready) return;
    const reqMask =
      overrideReq ||
      Object.fromEntries(SENSOR_IDS.map((sid) => [sid, !disabledSensors.includes(sid)]));
    const corrSpec = overrideCorr !== null ? overrideCorr : activeCorruptionPayload;
    const compare = overrideReq
      ? Object.values(reqMask).some((v) => !v) || Object.keys(corrSpec).length > 0
      : hasFault;
    const result = await executeInference({
      requested_availability_mask: reqMask,
      corruption_preset: corrSpec,
      compare_baseline: compare,
      mode,
      seed: Number(seed) || 42,
    });
    if (result) {
      setComparisonRun(result);
      setIsDirty(false);
    }
  };

  const applyIncidentScenario = (scenarioId) => {
    if (scenarioId === "rain_blur") {
      const nextCorr = { ..._initialCorruptions(), rgb: { type: "blur", severity: 3 } };
      setDisabledSensors([]);
      setCorruptions(nextCorr);
      void runCounterfactual(
        Object.fromEntries(SENSOR_IDS.map((s) => [s, true])),
        { rgb: { type: "blur", severity: 3 } },
      );
    } else if (scenarioId === "lidar_drop") {
      setDisabledSensors(["lidar"]);
      setCorruptions(_initialCorruptions());
      void runCounterfactual(
        Object.fromEntries(SENSOR_IDS.map((s) => [s, s !== "lidar"])),
        {},
      );
    } else if (scenarioId === "blackout_abstain") {
      setDisabledSensors([...SENSOR_IDS]);
      setCorruptions(_initialCorruptions());
      void runCounterfactual(Object.fromEntries(SENSOR_IDS.map((s) => [s, false])), {});
    }
  };

  const constellationSensors = SENSOR_IDS.map((sid) => {
    const isOff = disabledSensors.includes(sid);
    const hasCorr = Boolean(activeCorruptionPayload[sid]);
    const state = isOff ? "missing" : hasCorr ? "degraded" : "healthy";
    const statusLabel = isOff
      ? "Requested off"
      : hasCorr
        ? `${activeCorruptionPayload[sid].type} S${activeCorruptionPayload[sid].severity}`
        : "Requested on";
    return {
      id: sid,
      label: SENSOR_SHORT_LABELS[sid],
      state,
      statusLabel,
    };
  });

  const liveSensorMap = sensorStatusData?.sample_id === selectedSampleId ? sensorStatusData.sensor_status : {};
  const baselineSnap = comparisonRun?.baseline || null;
  const triggeredAbstain =
    comparisonRun?.decision === "ABSTAIN" &&
    (!baselineSnap || baselineSnap.decision !== "ABSTAIN");
  const uncertaintyDelta =
    baselineSnap != null && comparisonRun != null
      ? Number(comparisonRun.uncertainty_score ?? 0) - Number(baselineSnap.uncertainty_score ?? 0)
      : null;

  const rgbCorr = activeCorruptionPayload.rgb;
  const thermalCorr = activeCorruptionPayload.thermal;
  const classNames = comparisonRun?.class_names || Object.keys(comparisonRun?.scene_state || {});

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">Counterfactual Stress &amp; Corruption Lab</span>
          <h1 className={styles.title}>Failure Laboratory · Outages &amp; Seeded Corruptions</h1>
          <p className={styles.subtitle}>
            Disable sensor streams or inject seeded corruptions (blur, noise, occlusion, point dropout, frozen IMU, GPS
            jump) and compare baseline vs. fault-modified predictions and learned gate weights.
          </p>
        </div>

        <div className={styles.headerActions}>
          <Link to="/provenance" className="sf-btn-ghost">
            <span>Inspect Provenance Ledger</span>
            <ArrowUpRight size={14} aria-hidden="true" />
          </Link>
          <button type="button" className="sf-btn-ghost" onClick={resetAllFaults}>
            <RotateCcw size={14} aria-hidden="true" />
            <span>Reset All Faults</span>
          </button>
          <button
            type="button"
            className="sf-btn-primary"
            onClick={() => void runCounterfactual()}
            disabled={!selectedSampleId || inferring || !health?.model_ready}
          >
            <Activity size={15} aria-hidden="true" />
            <span>
              {inferring
                ? "Running Comparison..."
                : hasFault
                  ? "Run Baseline + Modified Inference"
                  : "Run Clean Baseline"}
            </span>
          </button>
        </div>
      </div>

      {(error || actionError) && (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{error || actionError}</span>
        </div>
      )}

      {/* 1-Click Incident Scenarios */}
      <section className={styles.incidentStrip} aria-label="1-Click edge fault scenarios">
        <span className="sf-data-label">1-Click Incident Demos</span>
        <div className={styles.chipRow}>
          <button
            type="button"
            className="sf-btn-ghost"
            disabled={!selectedSampleId || inferring || !health?.model_ready}
            onClick={() => applyIncidentScenario("rain_blur")}
          >
            Rain Glare (RGB Blur Sev-3)
          </button>
          <button
            type="button"
            className="sf-btn-ghost"
            disabled={!selectedSampleId || inferring || !health?.model_ready}
            onClick={() => applyIncidentScenario("lidar_drop")}
          >
            LiDAR Hardware Drop
          </button>
          <button
            type="button"
            className="sf-btn-ghost"
            disabled={!selectedSampleId || inferring || !health?.model_ready}
            onClick={() => applyIncidentScenario("blackout_abstain")}
          >
            Total Blackout → Fail-Safe ABSTAIN
          </button>
        </div>
      </section>

      {/* Experiment Parameters (Drive/Frame controlled cleanly in global header) */}
      <section className={styles.controlsBar} aria-label="Mode and deterministic seed">
        <div className={styles.controlFieldSmall}>
          <label className="sf-data-label" htmlFor="lab-mode-select">
            Inference Mode
          </label>
          <select
            id="lab-mode-select"
            className="sf-select"
            value={mode}
            onChange={(e) => {
              setMode(e.target.value);
              markModified();
            }}
          >
            <option value="accuracy_first">Accuracy First (Calibrated)</option>
            <option value="fast">Low-Latency Fast Path</option>
          </select>
        </div>

        <div className={styles.controlFieldSeed}>
          <label className="sf-data-label" htmlFor="lab-seed-input">
            Seed
          </label>
          <input
            id="lab-seed-input"
            type="number"
            className="sf-input"
            value={seed}
            min={0}
            max={999999}
            onChange={(e) => {
              setSeed(e.target.value);
              markModified();
            }}
          />
        </div>
      </section>

      {/* Constellation + Quick Masks */}
      <section className={styles.hudGrid}>
        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Interactive Fault Map</h2>
              <p className={styles.cardNote}>Click any sensor node to disable or restore its availability</p>
            </div>
          </div>
          <SensorConstellation
            sensors={constellationSensors}
            offSensors={disabledSensors}
            onNodeClick={(sid) => toggleSensor(sid)}
            interactiveLabel={(sid, off) =>
              `${off ? "Restore" : "Disable"} ${SENSOR_LABELS[sid] || sid} in requested mask`
            }
            legendNote="Map controls requested availability and previewed corruptions"
          />
        </article>

        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Requested Availability &amp; Quick Masks</h2>
              <p className={styles.cardNote}>
                Active corruptions: {activeCorruptionKeys.length} · Disabled streams: {disabledSensors.length}
              </p>
            </div>
          </div>

          <IntegrityMeter armed={SENSOR_IDS.length - disabledSensors.length} total={SENSOR_IDS.length} />

          <div className={styles.maskBlock}>
            <span className="sf-data-label">Quick Mask Scenarios</span>
            <div className={styles.chipRow}>
              {Object.entries(quickMasks).map(([key, mask]) => {
                const maskDisabled = SENSOR_IDS.filter((s) => !mask?.[s]);
                const isSelected =
                  maskDisabled.length === disabledSensors.length &&
                  maskDisabled.every((s) => disabledSensors.includes(s));
                return (
                  <button
                    key={key}
                    type="button"
                    className={styles.maskChip}
                    aria-pressed={isSelected}
                    onClick={() => applyQuickMask(mask)}
                  >
                    {QUICK_MASK_LABELS[key] || key}
                  </button>
                );
              })}
            </div>
          </div>

          {(rgbCorr || thermalCorr) && selectedSampleId ? (
            <div className={styles.previewStrip}>
              <span className="sf-data-label">Live Shard Corruption Preview</span>
              <div className={styles.previewThumbs}>
                {rgbCorr && !thumbFailed.rgb ? (
                  <figure className={styles.thumbBox}>
                    <figcaption>
                      RGB ({rgbCorr.type} Sev-{rgbCorr.severity})
                    </figcaption>
                    <img
                      src={getSamplePreviewUrl(selectedSampleId, "rgb", {
                        corruptionType: rgbCorr.type,
                        severity: rgbCorr.severity,
                        seed,
                      })}
                      alt={`RGB ${rgbCorr.type} corruption preview`}
                      onError={() => setThumbFailed((p) => ({ ...p, rgb: true }))}
                    />
                  </figure>
                ) : null}
                {thermalCorr && !thumbFailed.thermal ? (
                  <figure className={styles.thumbBox}>
                    <figcaption>
                      Thermal ({thermalCorr.type} Sev-{thermalCorr.severity})
                    </figcaption>
                    <img
                      src={getSamplePreviewUrl(selectedSampleId, "thermal", {
                        corruptionType: thermalCorr.type,
                        severity: thermalCorr.severity,
                        seed,
                      })}
                      alt={`Thermal ${thermalCorr.type} corruption preview`}
                      onError={() => setThumbFailed((p) => ({ ...p, thermal: true }))}
                    />
                  </figure>
                ) : null}
              </div>
            </div>
          ) : null}
        </article>
      </section>

      {/* 6-Sensor Switch & Seeded Corruption Rack */}
      <article className="sf-card">
        <div className={styles.cardHead}>
          <div>
            <h2 className={styles.cardTitle}>6-Sensor Mask &amp; Seeded Corruption Controls</h2>
            <p className={styles.cardNote}>
              {hasPresets
                ? "Select an incident preset or toggle individual stream masks and corruption severities"
                : "No corruption presets declared by service yet — availability masks remain active"}
            </p>
          </div>
          <span className={styles.rackIconLabel}>
            <Sliders size={14} aria-hidden="true" />
            <span>Requested Mask: {SENSOR_IDS.map((s) => `${SENSOR_SHORT_LABELS[s]}:${disabledSensors.includes(s) ? "OFF" : "ON"}`).join(" · ")}</span>
          </span>
        </div>

        <div className={styles.sensorRack}>
          {SENSOR_IDS.map((sid) => {
            const isOff = disabledSensors.includes(sid);
            const st = liveSensorMap[sid];
            const liveState = st?.state || "UNKNOWN";
            const sensorPresets = corruptionCatalog[sid] || [];
            const activeCorr = corruptions[sid] || { type: "none", severity: 2 };

            return (
              <div
                key={sid}
                className={styles.rackCard}
                data-disabled={isOff ? "true" : "false"}
                style={{ "--sensor-c": sensorCssVar(sid) }}
              >
                <div className={styles.rackTop}>
                  <div className={styles.rackNameGroup}>
                    <span className={styles.dot} aria-hidden="true" />
                    <span className={styles.rackName}>{SENSOR_LABELS[sid]}</span>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={!isOff}
                    aria-label={`${isOff ? "Restore" : "Disable"} ${SENSOR_LABELS[sid]} for counterfactual replay`}
                    className={styles.switchBtn}
                    onClick={() => toggleSensor(sid)}
                  >
                    {isOff ? "OFF" : "ON"}
                  </button>
                </div>

                <div className={styles.rackStatusRow}>
                  <span className={styles.rackMeta}>Live Stream</span>
                  <span className="sf-badge" data-tone={normalizeSensorState(liveState)}>
                    {liveState}
                  </span>
                </div>

                <div className={styles.presetControls}>
                  <div className={styles.presetField}>
                    <label className={styles.smallLabel} htmlFor={`corr-type-${sid}`}>
                      Corruption
                    </label>
                    <select
                      id={`corr-type-${sid}`}
                      className="sf-select"
                      disabled={isOff || sensorPresets.length === 0}
                      value={isOff ? "none" : activeCorr.type}
                      onChange={(e) => updateCorruption(sid, { type: e.target.value })}
                    >
                      <option value="none">Clean (none)</option>
                      {sensorPresets.map((preset) => (
                        <option key={preset} value={preset}>
                          {preset}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className={styles.sevField}>
                    <label className={styles.smallLabel} htmlFor={`corr-sev-${sid}`}>
                      Sev
                    </label>
                    <select
                      id={`corr-sev-${sid}`}
                      className="sf-select"
                      disabled={isOff || activeCorr.type === "none"}
                      value={activeCorr.severity}
                      onChange={(e) => updateCorruption(sid, { severity: Number(e.target.value) })}
                    >
                      {severities.map((sev) => (
                        <option key={sev} value={sev}>
                          {sev}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </article>

      {/* Baseline vs. Modified Comparison Output */}
      <article className="sf-card" aria-live="polite">
        <div className={styles.cardHead}>
          <div>
            <h2 className={styles.cardTitle}>Baseline vs. Modified Counterfactual Comparison</h2>
            <p className={styles.cardNote}>
              {comparisonRun
                ? `Run ${comparisonRun.run_id} · ${baselineSnap ? "Comparing clean baseline vs. injected fault" : "Clean baseline snapshot (no faults injected)"}`
                : "Side-by-side predictions populate immediately after running counterfactual inference"}
            </p>
          </div>
          {comparisonRun?.run_id ? (
            <Link to="/provenance" className="sf-btn-ghost">
              <span>View Provenance ({comparisonRun.run_id})</span>
              <ArrowUpRight size={14} aria-hidden="true" />
            </Link>
          ) : null}
        </div>

        {isDirty ? (
          <div className={styles.staleNotice}>
            Configuration changed since last run — trigger inference again to inspect updated counterfactual deltas.
          </div>
        ) : null}

        {!comparisonRun ? (
          <div className={styles.emptyComparison}>
            Toggle off one or more sensors or select a corruption preset above, then click{" "}
            <strong>Run Baseline + Modified Inference</strong> to inspect prediction deltas, gate redistribution, and
            abstention behavior.
          </div>
        ) : (
          <div className={styles.comparisonContent}>
            {triggeredAbstain ? (
              <div className={styles.abstainBanner} role="status">
                <ShieldAlert size={18} aria-hidden="true" />
                <div>
                  <strong>
                    {baselineSnap ? "ESTIMATE → ABSTAIN Triggered:" : "ABSTAIN Triggered:"}
                  </strong>{" "}
                  {comparisonRun.abstain_reason || "Calibrated safety gate halted estimation due to insufficient evidence."}
                </div>
              </div>
            ) : null}

            <SituationSummaryCard
              inference={comparisonRun}
              sensorStatusMap={comparisonRun.sensor_status}
              sampleId={comparisonRun.sample_id}
            />

            <ReconstructionEvidencePanel inference={comparisonRun} />

            {/* Summary Pair Cards */}
            <div className={styles.summaryPair}>
              {baselineSnap ? (
                <div className={styles.summaryBox}>
                  <span className="sf-data-label">Clean Baseline</span>
                  <div className={styles.summaryRow}>
                    <span className="sf-badge" data-tone={String(baselineSnap.decision).toLowerCase()}>
                      {baselineSnap.decision}
                    </span>
                    <span className="sf-mono">{baselineSnap.support_tier}</span>
                    <span className="sf-mono">
                      H = {Number(baselineSnap.uncertainty_score ?? 0).toFixed(4)}
                    </span>
                  </div>
                </div>
              ) : null}

              <div className={styles.summaryBox}>
                <span className="sf-data-label">{baselineSnap ? "Modified Under Fault" : "Baseline Result"}</span>
                <div className={styles.summaryRow}>
                  <span className="sf-badge" data-tone={String(comparisonRun.decision).toLowerCase()}>
                    {comparisonRun.decision}
                  </span>
                  <span className="sf-mono">{comparisonRun.support_tier}</span>
                  <span className="sf-mono">
                    H = {Number(comparisonRun.uncertainty_score ?? 0).toFixed(4)}
                    {uncertaintyDelta != null ? ` (Δ ${_formatDelta(uncertaintyDelta, 4)})` : ""}
                  </span>
                </div>
              </div>
            </div>

            {/* Gate Weight Redistribution */}
            <div>
              <h3 className={styles.subHeading}>
                Sensor Gate Weight (αₘ) {baselineSnap ? "Redistribution" : "Allocation"}
              </h3>
              <GateAllocationPanel
                sensorStatus={comparisonRun.sensor_status}
                baselineSensorStatus={baselineSnap?.sensor_status}
              />
            </div>

            {/* Structured Per-Class Prediction & Bucket Shift */}
            <div>
              <h3 className={styles.subHeading}>Per-Class Prediction &amp; Probability Shift</h3>
              <div className={styles.diffGrid}>
                {classNames.map((cname) => {
                  const baseCls = baselineSnap?.scene_state?.[cname];
                  const modCls = comparisonRun.scene_state?.[cname] || {};
                  const basePct =
                    baseCls?.presence_prob != null ? Math.round(Number(baseCls.presence_prob) * 100) : null;
                  const modPct =
                    modCls?.presence_prob != null ? Math.round(Number(modCls.presence_prob) * 100) : null;
                  const pctShift = basePct != null && modPct != null ? modPct - basePct : null;
                  const shiftedBucket = baseCls && baseCls.count_bucket !== modCls.count_bucket;
                  const gtCount = comparisonRun.ground_truth?.[cname];

                  return (
                    <div
                      key={cname}
                      className={styles.diffCard}
                      data-shifted={shiftedBucket ? "true" : "false"}
                    >
                      <div className={styles.diffTop}>
                        <strong>{cname}</strong>
                        <div className={styles.diffBadges}>
                          {gtCount != null ? (
                            <span
                              className={styles.gtTag}
                              title={comparisonRun.label_provenance || "Held-out LiDAR-annotated reference"}
                            >
                              Ref: {gtCount}
                            </span>
                          ) : null}
                          <EvidenceBadge value={modCls.status || "ABSTAINED"} />
                        </div>
                      </div>

                      <div className={styles.bucketCompare}>
                        {baseCls ? (
                          <>
                            <span className={styles.baseTag}>
                              {baseCls.count_bucket} ({basePct != null ? `${basePct}%` : "ABSTAIN"})
                            </span>
                            <ArrowRight size={13} aria-hidden="true" />
                          </>
                        ) : null}
                        <span className={styles.modTag}>
                          {modCls.count_bucket || "ABSTAINED"} ({modPct != null ? `${modPct}%` : "ABSTAINED"})
                        </span>
                        {pctShift != null ? (
                          <span className={styles.shiftVal}>
                            ({pctShift > 0 ? "+" : ""}
                            {pctShift}%)
                          </span>
                        ) : null}
                      </div>

                      <div className={styles.miniBuckets}>
                        {["0", "1", "2+"].map((b) => {
                          const mp = Math.round(Math.max(0, Math.min(1, Number(modCls.bucket_probs?.[b] ?? 0))) * 100);
                          const bp = baseCls
                            ? Math.round(Math.max(0, Math.min(1, Number(baseCls.bucket_probs?.[b] ?? 0))) * 100)
                            : null;
                          return (
                            <div key={b} className={styles.miniRow}>
                              <span className={styles.miniKey}>{b}</span>
                              <div className={styles.miniTrack}>
                                {bp != null ? (
                                  <div className={styles.miniBaseFill} style={{ width: `${bp}%` }} />
                                ) : null}
                                <div className={styles.miniModFill} style={{ width: `${mp}%` }} />
                              </div>
                              <span className={styles.miniPct}>{mp}%</span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        )}
      </article>
    </div>
  );
}
