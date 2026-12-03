import { ShieldAlert, ShieldCheck } from "lucide-react";

import styles from "./UncertaintyPanel.module.css";

export function UncertaintyPanel({ inference }) {
  if (!inference) {
    return (
      <div className={styles.empty}>
        Run calibrated inference to inspect scene Shannon entropy, calibration temperature, and abstention decisions.
      </div>
    );
  }

  const decision = inference.decision || "ABSTAIN";
  const isAbstain = decision === "ABSTAIN";
  const score = Number(inference.uncertainty_score ?? 1);
  const pct = Math.round(Math.max(0, Math.min(1, score)) * 100);
  const tone = score < 0.35 ? "low" : score < 0.7 ? "medium" : "high";
  const decomp = inference.uncertainty_decomposition || null;
  const conflict = decomp?.cross_modal_conflict != null ? Number(decomp.cross_modal_conflict) : null;

  return (
    <div className={styles.panel} data-decision={decision.toLowerCase()}>
      <div className={styles.topRow}>
        <div className={styles.decisionGroup}>
          {isAbstain ? (
            <ShieldAlert size={18} className={styles.coralIcon} aria-hidden="true" />
          ) : (
            <ShieldCheck size={18} className={styles.tealIcon} aria-hidden="true" />
          )}
          <div>
            <span className={styles.label}>Model Decision & Boundary</span>
            <div className={styles.decisionVal}>{decision}</div>
          </div>
        </div>
        <span className="sf-badge" data-tone={isAbstain ? "abstain" : "estimate"}>
          {inference.support_tier || "none"}
        </span>
      </div>

      {inference.abstain_reason ? (
        <div className={styles.abstainNote}>
          <strong>Abstention Reason:</strong> {inference.abstain_reason}
        </div>
      ) : null}

      <div className={styles.gaugeBlock}>
        <div className={styles.gaugeHead}>
          <span className={styles.label}>Calibrated Scene Entropy</span>
          <strong className={styles.entropyVal} data-band={tone}>
            {score.toFixed(4)} ({tone.toUpperCase()})
          </strong>
        </div>
        <div className={styles.track} role="progressbar" aria-valuenow={pct} aria-valuemin={0} aria-valuemax={100}>
          <div className={styles.fill} data-band={tone} style={{ width: `${pct}%` }} />
        </div>
      </div>

      {decomp ? (
        <div className={styles.decompStrip}>
          <div>
            <span className={styles.label}>Cross-Sensor JSD Conflict</span>
            <span className={styles.metaText}>
              {conflict != null ? conflict.toFixed(4) : "—"}
              {decomp.highest_conflict_sensor ? ` (${decomp.highest_conflict_sensor})` : ""}
            </span>
          </div>
          <div>
            <span className={styles.label}>Decomposition Scope</span>
            <span className={styles.metaText}>
              {decomp.mode === "ensemble_bald"
                ? `Epistemic ${Number(decomp.epistemic_uncertainty ?? 0).toFixed(3)} · Aleatoric ${Number(decomp.aleatoric_uncertainty ?? 0).toFixed(3)}`
                : "Single Model (Total H only)"}
            </span>
          </div>
        </div>
      ) : null}

      <div className={styles.metaGrid}>
        <div>
          <span className={styles.label}>Calibration</span>
          <span className={styles.metaText}>{inference.calibration_ref || "—"}</span>
        </div>
        <div>
          <span className={styles.label}>Latency</span>
          <span className={styles.metaText}>{inference.latency_ms ?? "—"} ms</span>
        </div>
        <div>
          <span className={styles.label}>Mode</span>
          <span className={styles.metaText}>{inference.mode || "accuracy_first"}</span>
        </div>
      </div>
    </div>
  );
}
