import { AlertTriangle, BrainCircuit, CheckCircle2, Eye, Layers, ShieldAlert, Sparkles } from "lucide-react";

import { useDomainConfig } from "../../state/InferaContext.jsx";
import { EvidenceBadge } from "../EvidenceBadge/EvidenceBadge.jsx";
import { ExplainAssistantPanel } from "../ExplainAssistantPanel/ExplainAssistantPanel.jsx";
import styles from "./SituationSummaryCard.module.css";

function _normalizeOverall(inference, sensorStatusMap, domain) {
  const sensorIds = domain.sensorOrder;
  const unitTerm = String(domain.terminology?.unit_label || "system").toLowerCase();
  if (!inference) {
    const anyFault = sensorIds.some((id) => {
      const st = String(sensorStatusMap?.[id]?.state || "UNKNOWN").toUpperCase();
      return !["HEALTHY", "UNKNOWN"].includes(st);
    });
    return {
      overallState: anyFault ? "INFERRED" : "OBSERVED",
      headline: anyFault
        ? "Live Stream Impairment Detected — Ready for Reconstructed Inference"
        : "Physical Streams Ready — Trigger Normal, Fault, or Recovery Workflow",
      environmental: anyFault
        ? `One or more streams in this ${unitTerm} capture are already missing or unsynchronized. Run calibrated inference or trigger any 1-click fault scenario above to inspect how INFERA reconstructs missing information and quantifies uncertainty.`
        : "All synchronized modalities are standing by for live inspection. Use the interactive scenario controls above to run a baseline observation, disconnect a sensor, inspect reconstruction, and restore it for revalidation.",
      availability: sensorIds.map((id) => `${domain.getSensorShortLabel(id)}: ${sensorStatusMap?.[id]?.state || "PENDING"}`).join(" · "),
      lostInfo: anyFault
        ? "Impaired or unavailable streams are isolated cleanly in Sensor Integrity while surviving streams remain active."
        : "No stream disconnected in baseline selection yet.",
      reconstruction:
        `Run any fault preset (e.g., Disconnect ${domain.getSensorShortLabel(sensorIds[0] || "primary")} or Drop Sensor) to generate temporary cross-modal spatial & scene reconstructions with temporal history.`,
      confidence:
        "Awaiting calibrated inference pass to measure normalized Shannon entropy (H) and cross-modal JSD divergence.",
      revalidation:
        "After inducing a sensor outage, restore the sensor or probe Recovery Timeline to observe hysteresis revalidation and gain recalibration.",
      confidencePct: null,
      entropy: null,
      sensorSummary: sensorIds.map((id) => {
        const st = sensorStatusMap?.[id] || {};
        return {
          sensor_id: id,
          label: domain.getSensorShortLabel(id),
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
      sensorIds.map((id) => {
        const st = (inference.sensor_status || sensorStatusMap || {})[id] || {};
        return {
          sensor_id: id,
          label: domain.getSensorShortLabel(id),
          health_state: st.state || "UNKNOWN",
          information_state: st.information_state || st.telemetry_status || "UNCERTAIN",
        };
      }),
  };
}

export function SituationSummaryCard({ inference, sensorStatusMap, sampleId }) {
  const domain = useDomainConfig();
  const vm = _normalizeOverall(inference, sensorStatusMap, domain);
  const sampleLabel = domain.terminology?.sample_label || "Frame";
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
    <section className={`sf-card ${styles.root}`} data-state={stateLower} aria-label="Situation Summary">
      <div className={styles.topBar}>
        <div className={styles.titleBlock}>
          <div className={styles.eyebrowRow}>
            <Sparkles size={13} className={styles.sparkIcon} aria-hidden="true" />
            <span className="sf-eyebrow">Situation Summary · {sampleLabel} {sampleId || "—"}</span>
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
          <div key={item.sensor_id} className={styles.sensorPill} style={{ "--c": domain.getSensorColor(item.sensor_id) }}>
            <span className={styles.sensorDot} aria-hidden="true" />
            <span className={styles.sensorName}>{domain.getSensorShortLabel(item.sensor_id) || item.label}</span>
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
            <span>Cross-Modal Reconstruction</span>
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

      <ExplainAssistantPanel inference={inference} sensorStatusMap={sensorStatusMap} />
    </section>
  );
}
