import { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  Pause,
  Play,
  RotateCcw,
} from "lucide-react";

import { EvidenceBadge } from "../../components/EvidenceBadge/EvidenceBadge.jsx";
import { useInfera } from "../../state/InferaContext.jsx";
import { normalizeSensorState } from "../../utils/sensorState.js";
import styles from "./RecoveryPage.module.css";

function _buildPolyline(steps, extractor, width = 560, height = 160, pad = 22) {
  if (!Array.isArray(steps) || steps.length === 0) return "";
  const innerW = width - pad * 2;
  const innerH = height - pad * 2;
  const denom = Math.max(1, steps.length - 1);
  return steps
    .map((step, idx) => {
      const x = pad + (idx / denom) * innerW;
      const val = Math.max(0, Math.min(1, Number(extractor(step) ?? 0)));
      const y = pad + (1 - val) * innerH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export function RecoveryPage() {
  const {
    health,
    datasets,
    domainConfig,
    drives,
    latestRecovery,
    simulatingRecovery,
    error,
    actionError,
    runRecoverySimulation,
  } = useInfera();

  const sensorIds = domainConfig.sensorOrder;
  const recoveryDrives = drives.filter((d) => d.has_recovery_clip);
  const selectableDrives = recoveryDrives.length > 0 ? recoveryDrives : drives;
  const budgetMaxSteps = Number(health?.budget?.max_recovery_steps || 10);
  const configuredK = latestRecovery?.recovery_valid_samples_K ?? datasets?.health_thresholds?.recovery_valid_samples_K ?? 5;

  const [clipDriveId, setClipDriveId] = useState("");
  const [faultySensor, setFaultySensor] = useState(() => sensorIds[0] || "rgb");
  const [faultMode, setFaultMode] = useState("MISSING");
  const [outageStart, setOutageStart] = useState(1);
  const [outageEnd, setOutageEnd] = useState(3);
  const [maxSteps, setMaxSteps] = useState(() => Math.min(10, budgetMaxSteps));

  useEffect(() => {
    if (sensorIds.length > 0 && !sensorIds.includes(faultySensor)) {
      setFaultySensor(sensorIds[0]);
    }
  }, [sensorIds, faultySensor]);

  const [activeStepIdx, setActiveStepIdx] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [formError, setFormError] = useState("");

  useEffect(() => {
    if (selectableDrives.length > 0 && !clipDriveId) {
      setClipDriveId(selectableDrives[0].drive_id);
    }
  }, [selectableDrives, clipDriveId]);

  useEffect(() => {
    setMaxSteps((prev) => Math.min(prev, budgetMaxSteps));
  }, [budgetMaxSteps]);

  const steps = Array.isArray(latestRecovery?.steps) ? latestRecovery.steps : [];

  useEffect(() => {
    setActiveStepIdx(0);
    setIsPlaying(steps.length > 1);
  }, [latestRecovery?.sim_id, steps.length]);

  useEffect(() => {
    if (!isPlaying || steps.length <= 1) return undefined;
    const timer = window.setInterval(() => {
      setActiveStepIdx((prev) => {
        if (prev + 1 >= steps.length) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, 650);
    return () => window.clearInterval(timer);
  }, [isPlaying, steps.length]);

  const handleRunSimulation = async (e) => {
    e.preventDefault();
    setFormError("");
    const sStart = Number(outageStart);
    const sEnd = Number(outageEnd);
    const sMax = Number(maxSteps);

    if (!Number.isInteger(sStart) || sStart < 0) {
      setFormError("Start step must be a whole number >= 0.");
      return;
    }
    if (!Number.isInteger(sEnd) || sEnd <= sStart) {
      setFormError("End step must be greater than Start step.");
      return;
    }
    if (!Number.isInteger(sMax) || sMax < 3 || sMax > budgetMaxSteps) {
      setFormError(`Max steps must be between 3 and ${budgetMaxSteps} for this deploy profile.`);
      return;
    }

    await runRecoverySimulation({
      clip_drive_id: clipDriveId || undefined,
      faulty_sensor: faultySensor,
      fault_mode: faultMode,
      outage_start: sStart,
      outage_end: Math.min(sEnd, sMax),
      max_steps: sMax,
    });
  };

  const activeStep = steps[Math.min(activeStepIdx, Math.max(0, steps.length - 1))] || null;

  const svgW = 560;
  const svgH = 160;
  const pad = 22;
  const innerW = svgW - pad * 2;
  const denom = Math.max(1, steps.length - 1);
  const outageX1 = latestRecovery ? pad + (Math.min(latestRecovery.outage_start, denom) / denom) * innerW : pad;
  const outageX2 = latestRecovery ? pad + (Math.min(latestRecovery.outage_end, denom) / denom) * innerW : pad;
  const cursorX = steps.length > 0 ? pad + (activeStepIdx / denom) * innerW : pad;

  const qualityLine = _buildPolyline(steps, (s) => s.faulty_sensor_quality, svgW, svgH, pad);
  const gateLine = _buildPolyline(steps, (s) => s.faulty_sensor_gate_weight, svgW, svgH, pad);
  const entropyLine = _buildPolyline(steps, (s) => s.uncertainty_score, svgW, svgH, pad);

  const applyRecoveryScenario = (sensor, mode, start, end) => {
    const sMax = Math.min(10, budgetMaxSteps);
    setFaultySensor(sensor);
    setFaultMode(mode);
    setOutageStart(start);
    setOutageEnd(end);
    setMaxSteps(sMax);
    setFormError("");
    void runRecoverySimulation({
      clip_drive_id: clipDriveId || undefined,
      faulty_sensor: sensor,
      fault_mode: mode,
      outage_start: start,
      outage_end: Math.min(end, sMax),
      max_steps: sMax,
    });
  };

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">Hysteresis &amp; Re-Entry Validation</span>
          <h1 className={styles.title}>Recovery Timeline &amp; Gate Warm-Up Simulator</h1>
          <p className={styles.subtitle}>
            Replay sequential drive clips with bounded sensor outages, trace MISSING / DEGRADED → RECOVERING → HEALTHY
            hysteresis transitions, and inspect quality qₘ and gate αₘ recovery ramps.
          </p>
        </div>
      </div>

      {/* Quick Scenario Presets */}
      <section className={styles.scenarioBar} aria-label="Named sensor recovery scenarios">
        <span className="sf-data-label">Quick Fault Recovery Scenarios</span>
        <div className={styles.scenarioChips}>
          {domainConfig.isDefaultCmht ? (
            <>
              <button
                type="button"
                className="sf-btn-ghost"
                disabled={simulatingRecovery || !health?.model_ready}
                onClick={() => applyRecoveryScenario("rgb", "MISSING", 1, 3)}
              >
                Tunnel RGB Blackout [1,3)
              </button>
              <button
                type="button"
                className="sf-btn-ghost"
                disabled={simulatingRecovery || !health?.model_ready}
                onClick={() => applyRecoveryScenario("lidar", "DEGRADED", 2, 4)}
              >
                LiDAR Rain Degraded [2,4)
              </button>
              <button
                type="button"
                className="sf-btn-ghost"
                disabled={simulatingRecovery || !health?.model_ready}
                onClick={() => applyRecoveryScenario("thermal", "MISSING", 1, 4)}
              >
                Thermal Brownout [1,4)
              </button>
            </>
          ) : (
            (domainConfig.recoveryScenarios || []).map((sc) => (
              <button
                key={sc.id}
                type="button"
                className="sf-btn-ghost"
                disabled={simulatingRecovery || !health?.model_ready}
                onClick={() =>
                  applyRecoveryScenario(
                    sc.faulty_sensor,
                    sc.fault_mode || "MISSING",
                    sc.outage_start ?? 1,
                    sc.outage_end ?? 3,
                  )
                }
              >
                {sc.label} [{sc.outage_start ?? 1},{sc.outage_end ?? 3})
              </button>
            ))
          )}
        </div>
      </section>

      {(error || actionError || formError) && (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{formError || error || actionError}</span>
        </div>
      )}

      {/* Simulation Parameter Form */}
      <form className={styles.configBar} onSubmit={handleRunSimulation} aria-label="Recovery simulation parameters">
        <div className={styles.fieldWide}>
          <label className="sf-data-label" htmlFor="recovery-clip-select">
            Sequential Clip Drive
          </label>
          <select
            id="recovery-clip-select"
            className="sf-select"
            title={clipDriveId || ""}
            value={clipDriveId}
            onChange={(e) => setClipDriveId(e.target.value)}
          >
            {selectableDrives.length === 0 && <option value="">Default recovery clip</option>}
            {selectableDrives.map((d) => {
              const id = String(d.drive_id || "").replace(/^drive_/, "");
              const shortDrive = id.length > 22 ? `${id.slice(0, 12)}…${id.slice(-8)}` : id;
              return (
                <option key={d.drive_id} value={d.drive_id}>
                  {shortDrive} ({d.sample_count}f{d.has_recovery_clip ? " · clip" : ""})
                </option>
              );
            })}
          </select>
        </div>

        <div className={styles.field}>
          <label className="sf-data-label" htmlFor="recovery-sensor-select">
            Faulty Sensor
          </label>
          <select
            id="recovery-sensor-select"
            className="sf-select"
            value={faultySensor}
            onChange={(e) => setFaultySensor(e.target.value)}
          >
            {sensorIds.map((sid) => (
              <option key={sid} value={sid}>
                {domainConfig.getSensorLabel(sid)}
              </option>
            ))}
          </select>
        </div>

        <div className={styles.field}>
          <label className="sf-data-label" htmlFor="recovery-mode-select">
            Fault Mode
          </label>
          <select
            id="recovery-mode-select"
            className="sf-select"
            value={faultMode}
            onChange={(e) => setFaultMode(e.target.value)}
          >
            <option value="MISSING">MISSING</option>
            <option value="DEGRADED">DEGRADED</option>
          </select>
        </div>

        <div className={styles.fieldNum}>
          <label className="sf-data-label" htmlFor="recovery-start-input">
            Start Step
          </label>
          <input
            id="recovery-start-input"
            type="number"
            className="sf-input"
            min={0}
            max={Math.max(1, budgetMaxSteps - 2)}
            value={outageStart}
            onChange={(e) => setOutageStart(Number(e.target.value))}
          />
        </div>

        <div className={styles.fieldNum}>
          <label className="sf-data-label" htmlFor="recovery-end-input">
            End Step
          </label>
          <input
            id="recovery-end-input"
            type="number"
            className="sf-input"
            min={1}
            max={budgetMaxSteps}
            value={outageEnd}
            onChange={(e) => setOutageEnd(Number(e.target.value))}
          />
        </div>

        <div className={styles.fieldNum}>
          <label className="sf-data-label" htmlFor="recovery-max-steps">
            Max Steps (Cap {budgetMaxSteps})
          </label>
          <input
            id="recovery-max-steps"
            type="number"
            className="sf-input"
            min={3}
            max={budgetMaxSteps}
            value={maxSteps}
            onChange={(e) => setMaxSteps(Number(e.target.value))}
          />
        </div>

        <div className={styles.submitWrap}>
          <button
            type="submit"
            className="sf-btn-primary"
            disabled={simulatingRecovery || !health?.model_ready}
          >
            <Activity size={15} aria-hidden="true" />
            <span>{simulatingRecovery ? "Simulating..." : "Simulate Recovery Clip"}</span>
          </button>
        </div>
      </form>

      {/* Lifecycle Rule Summary */}
      <article className="sf-card">
        <div className={styles.lifecycleHeader}>
          <div className={styles.lifecycleChain} aria-label="Hysteresis state sequence">
            {(() => {
              const observedTransitions = [];
              for (const st of steps) {
                const name = String(st.faulty_sensor_state || "").toUpperCase();
                if (name && observedTransitions[observedTransitions.length - 1] !== name) {
                  observedTransitions.push(name);
                }
              }
              const chain =
                observedTransitions.length > 0
                  ? observedTransitions
                  : ["HEALTHY", faultMode, `RECOVERING (K=${configuredK})`, "HEALTHY"];
              return chain.map((label, i) => {
                const raw = label.split(" ")[0];
                const tone =
                  raw === "RECOVERING"
                    ? "recovering"
                    : raw === "MISSING" || raw === "DEGRADED"
                      ? raw.toLowerCase()
                      : "healthy";
                const text =
                  label === "RECOVERING"
                    ? `RECOVERING (K=${configuredK})`
                    : label;
                return (
                  <span key={`${label}-${i}`} style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem" }}>
                    {i > 0 ? <span className={styles.arrow}>→</span> : null}
                    <span className="sf-badge" data-tone={tone}>
                      {text}
                    </span>
                  </span>
                );
              });
            })()}
          </div>

          {latestRecovery ? (
            <div className={styles.simMeta}>
              <span className="sf-mono">Sim: {latestRecovery.sim_id}</span>
              <span className="sf-mono">
                Recovered steps: <strong>{latestRecovery.recovered_steps ?? "Not yet healthy"}</strong>
              </span>
              {latestRecovery.revalidation_summary?.revalidated ? (
                <span className="sf-mono">
                  Revalidation: <strong>{Math.round(Number(latestRecovery.revalidation_summary.mean_agreement ?? 0) * 100)}% agreement</strong>{" "}
                  (MAE {Number(latestRecovery.revalidation_summary.mean_mae ?? 0).toFixed(3)}, Gain{" "}
                  {Number(latestRecovery.revalidation_summary.final_recalibration_gain ?? 1).toFixed(2)}x)
                </span>
              ) : null}
              <span className="sf-mono">{latestRecovery.total_latency_ms} ms</span>
            </div>
          ) : null}
        </div>
        {latestRecovery?.situation_summary?.summary ? (
          <div className={styles.recoverySummaryBox}>
            <EvidenceBadge value={latestRecovery.situation_summary.overall_information_state || "REVALIDATED"} />
            <p>{latestRecovery.situation_summary.summary}</p>
          </div>
        ) : null}
      </article>

      {!latestRecovery || steps.length === 0 ? (
        <article className={`sf-card ${styles.emptyState}`}>
          <p>
            Configure a sensor outage window above and click <strong>Simulate Recovery Clip</strong> to trace live
            state transitions, quality hysteresis, gate weights, and scene uncertainty over sequential shard frames.
          </p>
        </article>
      ) : (
        <>
          {/* Playback Controls + Interactive Step Strip */}
          <article className="sf-card">
            <div className={styles.playbackTop}>
              <div>
                <h2 className={styles.cardTitle}>
                  Animated State Timeline · {domainConfig.getSensorLabel(latestRecovery.faulty_sensor)}
                </h2>
                <p className={styles.cardNote}>
                  Drive: {latestRecovery.clip_drive_id} · Outage [{latestRecovery.outage_start},{" "}
                  {latestRecovery.outage_end}) · Step {activeStepIdx + 1} of {steps.length}
                </p>
              </div>

              <div className={styles.playbackBtns}>
                <button
                  type="button"
                  className="sf-btn-ghost"
                  onClick={() => {
                    setIsPlaying(false);
                    setActiveStepIdx(0);
                  }}
                  aria-label="Restart playback"
                >
                  <RotateCcw size={14} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="sf-btn-ghost"
                  onClick={() => {
                    setIsPlaying(false);
                    setActiveStepIdx((p) => Math.max(0, p - 1));
                  }}
                  disabled={activeStepIdx <= 0}
                  aria-label="Previous simulation step"
                >
                  <ChevronLeft size={14} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="sf-btn-primary"
                  onClick={() => {
                    if (!isPlaying && activeStepIdx >= steps.length - 1) setActiveStepIdx(0);
                    setIsPlaying((p) => !p);
                  }}
                >
                  {isPlaying ? <Pause size={14} aria-hidden="true" /> : <Play size={14} aria-hidden="true" />}
                  <span>{isPlaying ? "Pause" : "Play Timeline"}</span>
                </button>
                <button
                  type="button"
                  className="sf-btn-ghost"
                  onClick={() => {
                    setIsPlaying(false);
                    setActiveStepIdx((p) => Math.min(steps.length - 1, p + 1));
                  }}
                  disabled={activeStepIdx >= steps.length - 1}
                  aria-label="Next simulation step"
                >
                  <ChevronRight size={14} aria-hidden="true" />
                </button>
              </div>
            </div>

            <div className={styles.stepTrack} role="tablist" aria-label="Simulation step sequence">
              {steps.map((st, idx) => {
                const stateTone = normalizeSensorState(st.faulty_sensor_state);
                const selected = idx === activeStepIdx;
                return (
                  <button
                    key={st.sample_id || idx}
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    className={styles.stepPill}
                    data-state={stateTone}
                    data-outage={st.in_outage ? "true" : "false"}
                    data-active={selected ? "true" : "false"}
                    onClick={() => {
                      setIsPlaying(false);
                      setActiveStepIdx(idx);
                    }}
                  >
                    <span className={styles.stepNum}>t={st.step_index}</span>
                    <span className={styles.stepState}>{st.faulty_sensor_state}</span>
                    <span className={styles.stepMeta}>q={Number(st.faulty_sensor_quality ?? 0).toFixed(2)}</span>
                  </button>
                );
              })}
            </div>

            {/* Dual Metric Recovery Curve */}
            <div className={styles.chartBox}>
              <div className={styles.chartLegend}>
                <span className={styles.legItem} style={{ "--c": "var(--sf-teal)" }}>
                  <i /> Quality qₘ
                </span>
                <span className={styles.legItem} style={{ "--c": "var(--sf-blue)" }}>
                  <i /> Gate Weight αₘ
                </span>
                <span className={styles.legItem} style={{ "--c": "var(--sf-brass)" }}>
                  <i /> Scene Entropy H
                </span>
              </div>

              <svg
                viewBox={`0 0 ${svgW} ${svgH}`}
                className={styles.chartSvg}
                role="img"
                aria-label="Sensor quality, gate weight, and uncertainty over recovery steps"
              >
                <rect
                  x={outageX1}
                  y={pad}
                  width={Math.max(4, outageX2 - outageX1)}
                  height={svgH - pad * 2}
                  className={styles.outageShade}
                />
                {[0, 0.5, 1].map((tick) => {
                  const y = pad + (1 - tick) * (svgH - pad * 2);
                  return (
                    <g key={tick}>
                      <line x1={pad} y1={y} x2={svgW - pad} y2={y} className={styles.gridLine} />
                      <text x={4} y={y + 3} className={styles.axisText}>
                        {tick.toFixed(1)}
                      </text>
                    </g>
                  );
                })}
                <polyline fill="none" stroke="var(--sf-teal)" strokeWidth="2.4" points={qualityLine} />
                <polyline fill="none" stroke="var(--sf-blue)" strokeWidth="2.1" points={gateLine} />
                <polyline
                  fill="none"
                  stroke="var(--sf-brass)"
                  strokeWidth="1.9"
                  strokeDasharray="4 4"
                  points={entropyLine}
                />
                <line x1={cursorX} y1={pad} x2={cursorX} y2={svgH - pad} className={styles.cursorLine} />
              </svg>
            </div>
          </article>

          {/* Active Step Telemetry Inspector */}
          {activeStep ? (
            <section className={styles.twoColGrid} aria-live="polite">
              <article className="sf-card">
                <div className={styles.stepHead}>
                  <div>
                    <h3 className={styles.cardTitle}>
                      Active Frame t={activeStep.step_index} · {activeStep.sample_id}
                    </h3>
                    <p className={styles.cardNote}>
                      Decision: {activeStep.decision} · Tier: {activeStep.support_tier} · {activeStep.latency_ms} ms
                    </p>
                  </div>
                  <div style={{ display: "flex", flexWrap: "wrap", gap: "0.4rem" }}>
                    {activeStep.information_state ? <EvidenceBadge value={activeStep.information_state} /> : null}
                    <span className="sf-badge" data-tone={String(activeStep.decision || "").toLowerCase()}>
                      {activeStep.decision}
                    </span>
                  </div>
                </div>

                {activeStep.revalidation ? (
                  <div className={styles.stepRevalBanner}>
                    <EvidenceBadge value="REVALIDATED" />
                    <span>{activeStep.revalidation.summary}</span>
                  </div>
                ) : activeStep.reconstructed_estimate ? (
                  <div className={styles.stepReconBanner}>
                    <EvidenceBadge value="INFERRED" />
                    <span>
                      Outage temporary reconstruction active — est. activity{" "}
                      <strong>{Number(activeStep.reconstructed_estimate.activity_scalar ?? 0).toFixed(2)}</strong>,
                      presence prior{" "}
                      <strong>{Math.round(Number(activeStep.reconstructed_estimate.presence_prior ?? 0) * 100)}%</strong>.
                    </span>
                  </div>
                ) : null}

                <div className={styles.kpiMiniGrid}>
                  <div className={styles.kpiMini}>
                    <span className="sf-data-label">Faulty State</span>
                    <strong>{activeStep.faulty_sensor_state}</strong>
                  </div>
                  <div className={styles.kpiMini}>
                    <span className="sf-data-label">Quality qₘ</span>
                    <strong>{Number(activeStep.faulty_sensor_quality ?? 0).toFixed(3)}</strong>
                  </div>
                  <div className={styles.kpiMini}>
                    <span className="sf-data-label">Gate Weight αₘ</span>
                    <strong>{Number(activeStep.faulty_sensor_gate_weight ?? 0).toFixed(3)}</strong>
                  </div>
                  <div className={styles.kpiMini}>
                    <span className="sf-data-label">Uncertainty H</span>
                    <strong>{Number(activeStep.uncertainty_score ?? 0).toFixed(3)}</strong>
                  </div>
                </div>

                <div className={styles.sensorGrid}>
                  {sensorIds.map((sid) => {
                    const st = activeStep.sensor_states?.[sid] || {};
                    return (
                      <div key={sid} className={styles.sensorMini} style={{ "--sensor-c": domainConfig.getSensorColor(sid) }}>
                        <span className={styles.sensorLabel}>{domainConfig.getSensorShortLabel(sid)}</span>
                        <span className="sf-badge" data-tone={normalizeSensorState(st.state)}>
                          {st.state || "UNKNOWN"}
                        </span>
                        <span className="sf-mono">α={Number(st.gate_weight ?? 0).toFixed(2)}</span>
                      </div>
                    );
                  })}
                </div>
              </article>

              <article className="sf-card">
                <h3 className={styles.cardTitle}>Scene Count Buckets at t={activeStep.step_index}</h3>
                <div className={styles.sceneGrid}>
                  {Object.entries(activeStep.scene_state || {}).map(([cls, info]) => (
                    <div key={cls} className={styles.sceneChip}>
                      <div className={styles.sceneTop}>
                        <strong>{cls}</strong>
                        <EvidenceBadge value={info.status || "ABSTAINED"} />
                      </div>
                      <div className={styles.sceneVal}>
                        Bucket: <strong className="sf-mono">{info.count_bucket}</strong> · P(present):{" "}
                        <span className="sf-mono">
                          {info.presence_prob != null ? `${Math.round(Number(info.presence_prob) * 100)}%` : "ABSTAINED"}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </article>
            </section>
          ) : null}
        </>
      )}
    </div>
  );
}
