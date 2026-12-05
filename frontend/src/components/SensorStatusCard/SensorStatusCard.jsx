import { useDomainConfig } from "../../state/InferaContext.jsx";
import { EvidenceBadge } from "../EvidenceBadge/EvidenceBadge.jsx";
import { normalizeSensorState } from "../../utils/sensorState.js";
import styles from "./SensorStatusCard.module.css";

export function SensorStatusCard({ sensorId, status, selected = false, onSelect }) {
  const domain = useDomainConfig();
  const st = status || {};
  const healthState = st.state || "UNKNOWN";
  const norm = normalizeSensorState(healthState);
  const quality = st.quality != null ? Number(st.quality) : 0;
  const qualityPct = Math.round(Math.max(0, Math.min(1, quality)) * 100);
  const deltaText = st.delta_ms != null ? `${Number(st.delta_ms).toFixed(1)} ms` : "—";
  const gateText = st.gate_weight != null ? Number(st.gate_weight).toFixed(2) : "—";

  const Wrapper = onSelect ? "button" : "div";

  return (
    <Wrapper
      type={onSelect ? "button" : undefined}
      onClick={onSelect ? () => onSelect(sensorId) : undefined}
      className={styles.card}
      data-selected={selected ? "true" : "false"}
      data-state={norm}
      style={{ "--sensor-c": domain.getSensorColor(sensorId) }}
    >
      <div className={styles.top}>
        <div className={styles.nameGroup}>
          <span className={styles.swatch} aria-hidden="true" />
          <span className={styles.name}>{domain.getSensorLabel(sensorId)}</span>
        </div>
        <span className="sf-badge" data-tone={norm}>
          {healthState}
        </span>
      </div>

      <div className={styles.metrics}>
        <div>
          <span className={styles.metricLabel}>Sync</span>
          <strong className={styles.metricVal}>{st.synchrony_grade || "MISSING"}</strong>
        </div>
        <div>
          <span className={styles.metricLabel}>Delta</span>
          <strong className={styles.metricVal}>{deltaText}</strong>
        </div>
        <div>
          <span className={styles.metricLabel}>Gate α</span>
          <strong className={styles.metricVal}>{gateText}</strong>
        </div>
      </div>

      <div className={styles.qualityRow}>
        <div className={styles.track} aria-label={`${sensorId} quality ${qualityPct}%`}>
          <div className={styles.fill} style={{ width: `${qualityPct}%` }} />
        </div>
        <span className={styles.qualityText}>{quality.toFixed(2)}</span>
      </div>

      <div className={styles.footer}>
        <EvidenceBadge value={st.telemetry_status || "UNAVAILABLE"} />
        <span className={styles.reason}>{st.reason || "—"}</span>
      </div>
    </Wrapper>
  );
}
