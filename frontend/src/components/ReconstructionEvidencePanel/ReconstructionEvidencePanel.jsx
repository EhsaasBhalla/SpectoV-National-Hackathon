import { AlertTriangle, BrainCircuit, CheckCircle2, Clock3, ShieldAlert } from "lucide-react";

import { useDomainConfig } from "../../state/InferaContext.jsx";
import { EvidenceBadge } from "../EvidenceBadge/EvidenceBadge.jsx";
import styles from "./ReconstructionEvidencePanel.module.css";

export function ReconstructionEvidencePanel({ inference }) {
  const domain = useDomainConfig();
  if (!inference) return null;

  const recMap = inference.reconstruction?.reconstructed_modalities || {};
  const recEntries = Object.values(recMap);
  const revSensors = Object.values(inference.revalidation?.sensors || {});

  if (recEntries.length === 0 && revSensors.length === 0) {
    return null;
  }

  return (
    <section className={styles.wrap} aria-label="Missing-sensor reconstruction and revalidation evidence">
      {/* Revalidated Sensor Comparison Cards */}
      {revSensors.map((rev) => {
        const agreementPct = Math.round(Number(rev.pattern_agreement ?? 0) * 100);
        const recQuad = rev.prior_reconstructed?.spatial_map_2x2 || [0, 0, 0, 0];
        const obsQuad = rev.newly_observed?.spatial_map_2x2 || [0, 0, 0, 0];
        const quadLabels = ["NW", "NE", "SW", "SE"];

        return (
          <article key={`rev-${rev.sensor_id}`} className={`sf-card ${styles.revCard}`}>
            <div className={styles.cardHead}>
              <div>
                <div className={styles.titleLine}>
                  <CheckCircle2 size={16} className={styles.revIcon} aria-hidden="true" />
                  <h3 className={styles.title}>
                    Revalidated Restoration · {rev.sensor_label || domain.getSensorLabel(rev.sensor_id)}
                  </h3>
                </div>
                <p className={styles.subtitle}>{rev.summary}</p>
              </div>
              <EvidenceBadge value="REVALIDATED" />
            </div>

            <div className={styles.revKpiRow}>
              <div className={styles.revKpi}>
                <span className="sf-data-label">Spatial Agreement</span>
                <strong>{agreementPct}%</strong>
              </div>
              <div className={styles.revKpi}>
                <span className="sf-data-label">Reconstruction MAE</span>
                <strong>{Number(rev.reconstruction_mae ?? 0).toFixed(3)}</strong>
              </div>
              <div className={styles.revKpi}>
                <span className="sf-data-label">Recalibration Gain</span>
                <strong>{Number(rev.recalibration_gain ?? 1).toFixed(2)}x</strong>
              </div>
              <div className={styles.revKpi}>
                <span className="sf-data-label">Presence Delta</span>
                <strong>{Number(rev.presence_delta ?? 0).toFixed(3)}</strong>
              </div>
            </div>

            <div className={styles.compareGrid}>
              <div>
                <span className="sf-data-label">Prior Cross-Modal Proxy (Inferred)</span>
                <div className={styles.quadGrid}>
                  {quadLabels.map((lbl, qi) => (
                    <div key={`rq-${lbl}`} className={styles.quadCell}>
                      <span>{lbl}</span>
                      <strong>{Math.round(Number(recQuad[qi] ?? 0) * 100)}%</strong>
                    </div>
                  ))}
                </div>
              </div>
              <div>
                <span className="sf-data-label">Newly Restored Physical Observation (Observed)</span>
                <div className={styles.quadGrid} data-mode="observed">
                  {quadLabels.map((lbl, qi) => (
                    <div key={`oq-${lbl}`} className={styles.quadCell}>
                      <span>{lbl}</span>
                      <strong>{Math.round(Number(obsQuad[qi] ?? 0) * 100)}%</strong>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </article>
        );
      })}

      {/* Temporary Reconstructed Modality Representations */}
      {recEntries.length > 0 ? (
        <div className={styles.recGrid} data-single={recEntries.length === 1 ? "true" : "false"}>
          {recEntries.map((item) => {
            const rep = item.reconstructed_representation;
            const contribEntries = Object.entries(item.contributor_weights || {});
            const hist = item.historical_context || {};
            const isUncertain = item.information_state === "UNCERTAIN" || !item.reconstructable;
            const confPct = Math.round(Number(item.reconstruction_confidence ?? 0) * 100);

            return (
              <article
                key={item.sensor_id}
                className={`sf-card ${styles.recCard}`}
                data-uncertain={isUncertain ? "true" : "false"}
                style={{ "--c": domain.getSensorColor(item.sensor_id) }}
              >
                <div className={styles.cardHead}>
                  <div>
                    <div className={styles.titleLine}>
                      {isUncertain ? (
                        <ShieldAlert size={15} className={styles.warnIcon} aria-hidden="true" />
                      ) : (
                        <BrainCircuit size={15} className={styles.recIcon} aria-hidden="true" />
                      )}
                      <h3 className={styles.title}>
                        {item.sensor_label || domain.getSensorLabel(item.sensor_id)} · {item.failure_state}
                      </h3>
                    </div>
                    <p className={styles.subtitle}>Lost: {item.what_was_lost}</p>
                  </div>
                  <div className={styles.badgeStack}>
                    <EvidenceBadge value={item.information_state} />
                    <span className={styles.confText}>Conf: {confPct}%</span>
                  </div>
                </div>

                <p className={styles.whyText}>{item.why_inferred}</p>

                {rep ? (
                  <div className={styles.proxyBox}>
                    <div>
                      <span className="sf-data-label">
                        {["vector_telemetry", "timeseries_1d", "aux_imu_gps", "imu_gps_aux"].includes(
                          domain.sensorViewers[item.sensor_id],
                        )
                          ? "Shared 2×2 Scene Context Proxy"
                          : "Reconstructed 2×2 Spatial Activity"}
                      </span>
                      <div className={styles.quadGrid}>
                        {(rep.quad_labels || ["NW", "NE", "SW", "SE"]).map((lbl, qi) => {
                          const val = Number(rep.spatial_map_2x2?.[qi] ?? 0);
                          return (
                            <div
                              key={lbl}
                              className={styles.quadCell}
                              style={{
                                background: `color-mix(in oklab, var(--sf-blue) ${Math.round(8 + val * 32)}%, var(--sf-surface-muted))`,
                              }}
                            >
                              <span>{lbl}</span>
                              <strong>{Math.round(val * 100)}%</strong>
                            </div>
                          );
                        })}
                      </div>
                    </div>

                    <div>
                      <span className="sf-data-label">Inferred Range Occupancy &amp; Activity</span>
                      <div className={styles.rangeList}>
                        {(rep.range_labels || ["Near", "Mid", "Far"]).map((rlbl, ri) => {
                          const rv = Math.round(Number(rep.range_profile_3?.[ri] ?? 0) * 100);
                          return (
                            <div key={rlbl} className={styles.barRow}>
                              <span>{rlbl}</span>
                              <div className={styles.track}>
                                <div className={styles.fillBlue} style={{ width: `${rv}%` }} />
                              </div>
                              <strong>{rv}%</strong>
                            </div>
                          );
                        })}
                      </div>
                      <div className={styles.proxyNums}>
                        <span>Est. Activity: {Number(rep.activity_scalar ?? 0).toFixed(2)}</span>
                        <span>Presence Prior: {Math.round(Number(rep.presence_prior ?? 0) * 100)}%</span>
                      </div>
                    </div>
                  </div>
                ) : (
                  <div className={styles.uncertainBox}>
                    <AlertTriangle size={14} aria-hidden="true" />
                    <span>No reliable temporary proxy generated — insufficient cross-modal evidence.</span>
                  </div>
                )}

                {contribEntries.length > 0 || hist.used || rep?.reconstruction_mode === "learned_cross_modal_mae" ? (
                  <div className={styles.contribRow}>
                    <span className="sf-data-label">Reconstruction Contributors &amp; History</span>
                    <div className={styles.contribChips}>
                      {rep?.reconstruction_mode === "learned_cross_modal_mae" ? (
                        <span className={styles.histChip}>Cross-Modal MAE</span>
                      ) : null}
                      {contribEntries.map(([src, w]) => (
                        <span key={src} className={styles.contribChip}>
                          {domain.getSensorShortLabel(src)}: {item.contributor_percentages?.[src] ?? Math.round(Number(w) * 100)}%
                        </span>
                      ))}
                      {hist.used ? (
                        <span className={styles.histChip}>
                          <Clock3 size={11} aria-hidden="true" />
                          <span>
                            History t-{hist.frames_ago} ({hist.display_pct ?? Math.round(Number(hist.weight ?? 0) * 100)}%)
                          </span>
                        </span>
                      ) : null}
                    </div>
                  </div>
                ) : null}

                <div className={styles.limitNote}>
                  <strong>Limitation:</strong> {item.limitations}
                </div>
              </article>
            );
          })}
        </div>
      ) : null}
    </section>
  );
}
