import { AlertTriangle, BrainCircuit, CheckCircle2, Eye, Layers, ShieldAlert, Sparkles } from "lucide-react";

import { EvidenceBadge } from "../EvidenceBadge/EvidenceBadge.jsx";
import { SENSOR_IDS, SENSOR_SHORT_LABELS, sensorCssVar } from "../../utils/sensorState.js";
import styles from "./SituationSummaryCard.module.css";

function _normalizeOverall(inference, sensorStatusMap) {
  if (!inference) {
    const anyFault = SENSOR_IDS.some((id) => {
      const st = String(sensorStatusMap?.[id]?.state || "UNKNOWN").toUpperCase();
      return !["HEALTHY", "UNKNOWN"].includes(st);
    });
    return {
      overallState: anyFault ? "INFERRED" : "OBSERVED",
      headline: anyFault
        ? "Live Stream Impairment Detected — Ready for Reconstructed Inference"
        : "Physical Streams Ready — Trigger Normal, Fault, or Recovery Workflow",
      environmental: anyFault
        ? "One or more streams in this driving frame are already missing or unsynchronized. Run inference or use the 1-click fault demo below to inspect how INFERA reconstructs missing information and quantifies uncertainty."
        : "All synchronized modalities are standing by for live inspection. Use the interactive scenario controls below to run baseline observation, disconnect a sensor, inspect reconstruction, and restore it for revalidation.",
      availability: SENSOR_IDS.map((id) => `${SENSOR_SHORT_LABELS[id]}: ${sensorStatusMap?.[id]?.state || "PENDING"}`).join(" · "),
      lostInfo: anyFault
        ? "Impaired or unavailable streams are highlighted below; surviving streams remain isolated cleanly."
        : "No stream disconnected in baseline selection yet.",
      reconstruction:
        "Run any fault preset (e.g., Disconnect Camera or Fail LiDAR) to generate temporary cross-modal spatial & scene reconstructions with temporal history.",
      confidence:
        "Awaiting calibrated inference pass to measure normalized Shannon entropy (H) and cross-modal JSD divergence.",
      revalidation:
        "After inducing a sensor outage, restore the sensor or probe Recovery Timeline to observe K=4 hysteresis comparison and gain recalibration.",
      confidencePct: null,
      entropy: null,
      sensorSummary: SENSOR_IDS.map((id) => {
        const st = sensorStatusMap?.[id] || {};
        return {
          sensor_id: id,
          label: SENSOR_SHORT_LABELS[id],
          health_state: st.state || "PENDING",
          information_state: st.telemetry_status === "OBSERVED" ? "OBSERVED" : "UNCERTAIN",
        };
      }),
    };
  }

  const sit = inference.situation_summary || {};
  const score = inference.uncertainty_score != null ? Number(inference.uncertainty_score) : null;
  const confPct =
    sit.confidence_pct != null
      ? Number(sit.confidence_pct)
      : score != null
        ? Math.round(Math.max(0, Math.min(1, 1 - score)) * 100)
        : null;

  return {
    overallState: sit.overall_information_state || (inference.decision === "ABSTAIN" ? "UNCERTAIN" : "INFERRED"),
    headline: sit.headline || (inference.decision === "ABSTAIN" ? "Safety Abstention Active" : "Multimodal Inference Complete"),
    environmental: sit.environmental_situation || "",
    availability: sit.sensor_availability_narrative || "",
    lostInfo: sit.lost_information || "",
    reconstruction: sit.ai_reconstruction_narrative || "",
    confidence: sit.confidence_and_uncertainty_narrative || "",
    revalidation: sit.recovery_revalidation_narrative || "",
    confidencePct: confPct,
    entropy: score,
    sensorSummary:
      sit.sensor_states_summary ||
      SENSOR_IDS.map((id) => {
        const st = (inference.sensor_status || sensorStatusMap || {})[id] || {};
        return {
          sensor_id: id,
          label: SENSOR_SHORT_LABELS[id],
          health_state: st.state || "UNKNOWN",
          information_state: st.information_state || st.telemetry_status || "UNCERTAIN",
        };
      }),
  };
}

export function SituationSummaryCard({ inference, sensorStatusMap, sampleId }) {
  const vm = _normalizeOverall(inference, sensorStatusMap);
  const stateLower = String(vm.overallState || "observed").toLowerCase();

  const StateIcon =
    stateLower === "revalidated"
      ? CheckCircle2
      : stateLower === "uncertain"
        ? ShieldAlert
        : stateLower === "inferred"
          ? BrainCircuit
          : Eye;

  return (
    <section className={`sf-card ${styles.root}`} data-state={stateLower} aria-label="AI Situation Summary">
      <div className={styles.topBar}>
        <div className={styles.titleBlock}>
          <div className={styles.eyebrowRow}>
            <Sparkles size={13} className={styles.sparkIcon} aria-hidden="true" />
            <span className="sf-eyebrow">Primary AI Situation Summary · Frame {sampleId || "—"}</span>
          </div>
          <h2 className={styles.headline}>
            <StateIcon size={19} className={styles.headIcon} aria-hidden="true" />
            <span>{vm.headline}</span>
          </h2>
        </div>

        <div className={styles.verdictPills}>
          <EvidenceBadge value={vm.overallState} />
          {vm.confidencePct != null ? (
            <div className={styles.confChip}>
              <span>Confidence</span>
              <strong>{vm.confidencePct}%</strong>
              {vm.entropy != null ? <span className={styles.entropyTag}>H={vm.entropy.toFixed(3)}</span> : null}
            </div>
          ) : null}
        </div>
      </div>

      <p className={styles.envLead}>{vm.environmental}</p>

      {/* Per-Modality Epistemic State Strip */}
      <div className={styles.sensorStrip} aria-label="Per-modality information states">
        {vm.sensorSummary.map((item) => (
          <div key={item.sensor_id} className={styles.sensorPill} style={{ "--c": sensorCssVar(item.sensor_id) }}>
            <span className={styles.sensorDot} aria-hidden="true" />
            <span className={styles.sensorName}>{SENSOR_SHORT_LABELS[item.sensor_id] || item.label}</span>
            <span className={styles.healthTag}>{item.health_state}</span>
            <EvidenceBadge value={item.information_state} />
          </div>
        ))}
      </div>

      {/* 4 Structured Natural-Language Reasoning Cards */}
      <div className={styles.qaGrid}>
        <div className={styles.qaItem}>
          <div className={styles.qaHead}>
            <Layers size={13} aria-hidden="true" />
            <span>Operational vs. Failed Modalities</span>
          </div>
          <p>{vm.availability}</p>
        </div>

        <div className={styles.qaItem}>
          <div className={styles.qaHead}>
            <AlertTriangle size={13} aria-hidden="true" />
            <span>What Information Was Lost</span>
          </div>
          <p>{vm.lostInfo}</p>
        </div>

        <div className={styles.qaItem}>
          <div className={styles.qaHead}>
            <BrainCircuit size={13} aria-hidden="true" />
            <span>How AI Reconstructed Missing Context</span>
          </div>
          <p>{vm.reconstruction}</p>
        </div>

        <div className={styles.qaItem}>
          <div className={styles.qaHead}>
            <CheckCircle2 size={13} aria-hidden="true" />
            <span>Uncertainty, Unknowns &amp; Recovery</span>
          </div>
          <p>{vm.confidence}</p>
          {vm.revalidation ? <p className={styles.subNote}>{vm.revalidation}</p> : null}
        </div>
      </div>
    </section>
  );
}
