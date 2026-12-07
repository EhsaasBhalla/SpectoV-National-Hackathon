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
import { normalizeSensorState } from "../../utils/sensorState.js";
import styles from "./FailureLabPage.module.css";

function _initialCorruptions(sensorIds) {
  return Object.fromEntries(sensorIds.map((s) => [s, { type: "none", severity: 2 }]));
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
    domainConfig,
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

  const sensorIds = domainConfig.sensorOrder;
  const [disabledSensors, setDisabledSensors] = useState([]);
  const [corruptions, setCorruptions] = useState(() => _initialCorruptions(sensorIds));
  const [mode, setMode] = useState("accuracy_first");
  const [seed, setSeed] = useState(42);
  const [comparisonRun, setComparisonRun] = useState(() =>
    latestInference?.baseline && latestInference?.sample_id === selectedSampleId ? latestInference : null,
  );
  const [isDirty, setIsDirty] = useState(false);
  const [thumbFailed, setThumbFailed] = useState({});
  const prevSampleIdRef = useRef(selectedSampleId);

  useEffect(() => {
    setThumbFailed({});
  }, [selectedSampleId, corruptions, seed]);

  useEffect(() => {
    setDisabledSensors((prev) => prev.filter((sid) => sensorIds.includes(sid)));
    setCorruptions((prev) => {
      const next = _initialCorruptions(sensorIds);
      for (const sid of sensorIds) {
        if (prev[sid]) next[sid] = prev[sid];
      }
      return next;
    });
  }, [domainConfig.domainId, sensorIds]);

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
  const quickMasks = domainConfig.quickMasks;
  const quickMaskLabels = domainConfig.quickMaskLabels;

  const activeCorruptionPayload = {};
  for (const sid of sensorIds) {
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
    const nextOff = sensorIds.filter((sid) => !maskObj?.[sid]);
    setDisabledSensors(nextOff);
    markModified();
  };

  const updateCorruption = (sid, patch) => {
    setCorruptions((prev) => ({
      ...prev,
      [sid]: { ...(prev[sid] || { type: "none", severity: 2 }), ...patch },
    }));
    markModified();
  };

  const resetAllFaults = () => {
    setDisabledSensors([]);
    setCorruptions(_initialCorruptions(sensorIds));
    setComparisonRun(null);
    setIsDirty(false);
  };

  const runCounterfactual = async (overrideReq = null, overrideCorr = null) => {
    if (!selectedSampleId || inferring || !health?.model_ready) return;
    const reqMask =
      overrideReq ||
      Object.fromEntries(sensorIds.map((sid) => [sid, !disabledSensors.includes(sid)]));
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
    if (domainConfig.isDefaultCmht) {
      if (scenarioId === "rain_blur") {
        const nextCorr = { ..._initialCorruptions(sensorIds), rgb: { type: "blur", severity: 3 } };
        setDisabledSensors([]);
        setCorruptions(nextCorr);
        void runCounterfactual(
          Object.fromEntries(sensorIds.map((s) => [s, true])),
          { rgb: { type: "blur", severity: 3 } },
        );
      } else if (scenarioId === "lidar_drop") {
        setDisabledSensors(["lidar"]);
        setCorruptions(_initialCorruptions(sensorIds));
        void runCounterfactual(
          Object.fromEntries(sensorIds.map((s) => [s, s !== "lidar"])),
          {},
        );
      } else if (scenarioId === "blackout_abstain") {
        setDisabledSensors([...sensorIds]);
        setCorruptions(_initialCorruptions(sensorIds));
        void runCounterfactual(Object.fromEntries(sensorIds.map((s) => [s, false])), {});
      }
      return;
    }

    const matched = (domainConfig.failureLabScenarios || []).find((sc) => sc.id === scenarioId);
    if (!matched) return;
    const avMask = matched.availability_mask || Object.fromEntries(sensorIds.map((s) => [s, true]));
    const nextOff = sensorIds.filter((s) => avMask[s] === false);
    const corrMap = matched.corruption_preset || {};
    const nextCorr = { ..._initialCorruptions(sensorIds), ...corrMap };
    setDisabledSensors(nextOff);
    setCorruptions(nextCorr);
    void runCounterfactual(avMask, corrMap);
  };

  const constellationSensors = sensorIds.map((sid) => {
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
      label: domainConfig.getSensorShortLabel(sid),
      viewer_type: domainConfig.sensorViewers[sid],
      color: domainConfig.getSensorColor(sid),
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

  const imageCorruptions = domainConfig.sensors
    .filter((s) => s.viewer_type === "image_2d" && activeCorruptionPayload[s.sensor_id])
    .map((s) => ({ spec: s, corr: activeCorruptionPayload[s.sensor_id] }));
  const classNames = comparisonRun?.class_names || domainConfig.classNames || Object.keys(comparisonRun?.scene_state || {});
  const countBuckets = comparisonRun?.count_buckets || domainConfig.countBuckets;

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
        <span className="sf-data-label">1-Click Incident Scenarios</span>
        <div className={styles.chipRow}>
          {domainConfig.isDefaultCmht ? (
            <>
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
            </>
          ) : (
            (domainConfig.failureLabScenarios || []).map((sc) => (
              <button
                key={sc.id}
                type="button"
                className="sf-btn-ghost"
                disabled={!selectedSampleId || inferring || !health?.model_ready}
                onClick={() => applyIncidentScenario(sc.id)}
              >
                {sc.label}
              </button>
            ))
          )}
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
              `${off ? "Restore" : "Disable"} ${domainConfig.getSensorLabel(sid)} in requested mask`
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

          <IntegrityMeter armed={sensorIds.length - disabledSensors.length} total={sensorIds.length} />

          <div className={styles.maskBlock}>
            <span className="sf-data-label">Quick Mask Scenarios</span>
            <div className={styles.chipRow}>
              {Object.entries(quickMasks).map(([key, mask]) => {
                const maskDisabled = sensorIds.filter((s) => !mask?.[s]);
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
                    {quickMaskLabels[key] || key}
                  </button>
                );
              })}
            </div>
          </div>

          {imageCorruptions.length > 0 && selectedSampleId ? (
            <div className={styles.previewStrip}>
              <span className="sf-data-label">Live Shard Corruption Preview</span>
              <div className={styles.previewThumbs}>
                {imageCorruptions.map(({ spec, corr }) =>
                  thumbFailed[spec.sensor_id] ? null : (
                    <figure key={`prev-${spec.sensor_id}`} className={styles.thumbBox}>
                      <figcaption>
                        {spec.short_label} ({corr.type} Sev-{corr.severity})
                      </figcaption>
                      <img
                        src={getSamplePreviewUrl(selectedSampleId, spec.sensor_id, {
                          corruptionType: corr.type,
                          severity: corr.severity,
                          seed,
                        })}
                        alt={`${spec.short_label} ${corr.type} corruption preview`}
                        onError={() => setThumbFailed((p) => ({ ...p, [spec.sensor_id]: true }))}
                      />
                    </figure>
                  ),
                )}
              </div>
            </div>
          ) : null}
        </article>
      </section>

      {/* N-Sensor Switch & Seeded Corruption Rack */}
      <article className="sf-card">
        <div className={styles.cardHead}>
          <div>
            <h2 className={styles.cardTitle}>
              {domainConfig.isDefaultCmht
                ? "6-Sensor Mask & Seeded Corruption Controls"
                : `${sensorIds.length}-Sensor Mask & Seeded Corruption Controls`}
            </h2>
            <p className={styles.cardNote}>
              {hasPresets
                ? "Select an incident preset or toggle individual stream masks and corruption severities"
                : "No corruption presets declared by service yet — availability masks remain active"}
            </p>
          </div>
          <span className={styles.rackIconLabel}>
            <Sliders size={14} aria-hidden="true" />
            <span>
              Requested Mask:{" "}
              {sensorIds
                .map((s) => `${domainConfig.getSensorShortLabel(s)}:${disabledSensors.includes(s) ? "OFF" : "ON"}`)
                .join(" · ")}
            </span>
          </span>
        </div>

        <div className={styles.sensorRack}>
          {sensorIds.map((sid) => {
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
                style={{ "--sensor-c": domainConfig.getSensorColor(sid) }}
              >
                <div className={styles.rackTop}>
                  <div className={styles.rackNameGroup}>
                    <span className={styles.dot} aria-hidden="true" />
                    <span className={styles.rackName}>{domainConfig.getSensorLabel(sid)}</span>
                  </div>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={!isOff}
                    aria-label={`${isOff ? "Restore" : "Disable"} ${domainConfig.getSensorLabel(sid)} for counterfactual replay`}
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
                          {modPct != null ? `${modCls.count_bucket} (${modPct}%)` : modCls.count_bucket || "ABSTAINED"}
                        </span>
                        {pctShift != null ? (
                          <span className={styles.shiftVal}>
                            ({pctShift > 0 ? "+" : ""}
                            {pctShift}%)
                          </span>
                        ) : null}
                      </div>

                      <div className={styles.miniBuckets}>
                        {countBuckets.map((b) => {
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
