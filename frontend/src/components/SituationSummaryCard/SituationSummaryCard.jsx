import { AlertTriangle, BrainCircuit, CheckCircle2, Eye, Layers, ShieldAlert, Sparkles } from "lucide-react";

import { useDomainConfig } from "../../state/InferaContext.jsx";
import { EvidenceBadge } from "../EvidenceBadge/EvidenceBadge.jsx";
import { ExplainAssistantPanel } from "../ExplainAssistantPanel/ExplainAssistantPanel.jsx";
import styles from "./SituationSummaryCard.module.css";

function _normalizeOverall(inference, sensorStatusMap, domain) {
  const sensorIds = domain.sensorOrder;
  const unitTerm = String(domain.terminology?.unit_label || "system").toLowerCase();
  if (!inference) {
    const healthyIds = [];
    const unsyncedIds = [];
    const faultedIds = [];
    let minHealthyQ = 1.0;

    sensorIds.forEach((id) => {
      const st = sensorStatusMap?.[id] || {};
      const state = String(st.state || "UNKNOWN").toUpperCase();
      const q = Number(st.quality ?? 0);
      if (state === "HEALTHY") {
        healthyIds.push(id);
        if (q < minHealthyQ) minHealthyQ = q;
      } else if (state === "UNSYNCED") {
        unsyncedIds.push(id);
      } else if (state !== "UNKNOWN") {
        faultedIds.push(id);
      }
    });

    const impairedIds = [...unsyncedIds, ...faultedIds];
    const hasLoadedTelemetry = healthyIds.length + impairedIds.length > 0;
    const anyFault = impairedIds.length > 0;
    const fmtPre = (id) => {
      const st = sensorStatusMap?.[id] || {};
      const state = String(st.state || "PENDING").toUpperCase();
      const q = Number(st.quality ?? 0).toFixed(2);
      const sync = st.synchrony_grade ? `, ${st.synchrony_grade}` : "";
      return `${domain.getSensorLabel(id)} (${state}, q=${q}${sync})`;
    };

    const availLines = [
      `Operational (${healthyIds.length}): ${healthyIds.length > 0 ? healthyIds.map(fmtPre).join(", ") : hasLoadedTelemetry ? "none" : "loading..."}.`,
    ];
    if (unsyncedIds.length > 0) {
      availLines.push(`Unsynced (${unsyncedIds.length}): ${unsyncedIds.map(fmtPre).join(", ")}.`);
    }
    if (faultedIds.length > 0) {
      availLines.push(`Impaired / Offline (${faultedIds.length}): ${faultedIds.map(fmtPre).join(", ")}.`);
    }

    const lostLines = impairedIds.map((id) => {
      const st = sensorStatusMap?.[id] || {};
      const state = String(st.state || "UNAVAILABLE").toUpperCase();
      const q = Number(st.quality ?? 0).toFixed(2);
      const reason = st.reason && st.reason !== "ok" ? `, ${st.reason}` : "";
      const sync = st.synchrony_grade ? `, sync=${st.synchrony_grade}` : "";
      return `${domain.getSensorLabel(id)} [${state}${sync}, q=${q}${reason}]: pre-fusion telemetry isolated.`;
    });

    const healthyNames = healthyIds.map((id) => domain.getSensorShortLabel(id)).join(", ");
    const impairedNames = impairedIds.map((id) => domain.getSensorShortLabel(id)).join(", ");
    const returnVerb = impairedIds.length === 1 ? "returns" : "return";
    const minQDisp = healthyIds.length > 0 ? minHealthyQ.toFixed(2) : "—";

    return {
      overallState: anyFault ? "INFERRED" : "OBSERVED",
      headline: !hasLoadedTelemetry
        ? "Loading Stream Telemetry — Awaiting Sample Pre-Check"
        : anyFault
          ? `${impairedIds.length} Pre-Check Impairment(s) Detected (${impairedNames}) — Ready for Fusion & Reconstruction`
          : `All ${healthyIds.length}/${sensorIds.length} Physical Streams Healthy — Ready for Calibrated Fusion`,
      environmental: !hasLoadedTelemetry
        ? `Fetching pre-normalization health and latency checks for ${unitTerm} streams.`
        : anyFault
          ? `${impairedIds.length} stream(s) in this ${unitTerm} capture (${impairedNames}) failed pre-norm/sync checks, while ${healthyIds.length} stream(s) (${healthyNames}) remain synchronized. Click Run Calibrated Inference or any scenario above to compute V3 gate weights and cross-modal proxies.`
          : `All ${sensorIds.length} synchronized streams passed pre-norm checks (min q=${minQDisp}). Run Calibrated Inference or trigger any scenario above to compute gate weights, entropy, and fault counterfactuals.`,
      availability: availLines.join("\n"),
      lostInfo: !hasLoadedTelemetry
        ? "Inspecting physical telemetry quality and synchronization status..."
        : anyFault
          ? lostLines.join("\n")
          : `No degraded or unsynced streams detected in pre-check (${healthyIds.length}/${sensorIds.length} healthy, min q=${minQDisp}).`,
      reconstruction: !hasLoadedTelemetry
        ? "Awaiting sensor availability audit before standing by for cross-modal reconstruction."
        : anyFault
          ? `Standing by to reconstruct ${impairedIds.length} impaired stream(s) (${impairedNames}) using ${healthyIds.length} surviving feed(s) (${healthyNames}) + V3 MAE upon inference execution (0 proxies computed before run).`
          : `No missing-modality proxy required for baseline (${healthyIds.length}/${sensorIds.length} observed); run inference to inspect learned gate weights α_m.`,
      confidence:
        "Awaiting calibrated forward pass to measure normalized Shannon entropy (H), ensemble BALD disagreement, and cross-modal JSD divergence.",
      revalidation: anyFault
        ? `When ${impairedNames} ${returnVerb} synchronized within budget, INFERA compares reconstructed 2×2 patterns against physical observations for REVALIDATED handoff.`
        : "After inducing a sensor outage, restore the sensor or probe Recovery Timeline to observe hysteresis revalidation and gain recalibration.",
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
