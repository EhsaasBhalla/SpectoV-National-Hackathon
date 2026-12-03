import { EvidenceBadge } from "../EvidenceBadge/EvidenceBadge.jsx";
import { SENSOR_LABELS, normalizeSensorState, sensorCssVar } from "../../utils/sensorState.js";
import styles from "./TimestampHealthRow.module.css";

const MAX_DISPLAY_DELTA_MS = 150;

export function TimestampHealthRow({ sensorId, status }) {
  const st = status || {};
  const normState = normalizeSensorState(st.state);
  const delta = st.delta_ms != null ? Number(st.delta_ms) : null;
  const barPct = delta != null ? Math.round(Math.min(1, delta / MAX_DISPLAY_DELTA_MS) * 100) : 0;

  return (
    <div className={styles.row} style={{ "--sensor-c": sensorCssVar(sensorId) }}>
      <div className={styles.sensorCol}>
        <span className={styles.dot} aria-hidden="true" />
        <span className={styles.name}>{SENSOR_LABELS[sensorId] || sensorId}</span>
      </div>

      <span className="sf-badge" data-tone={normState}>
        {st.state || "UNKNOWN"}
      </span>

      <span className={styles.syncGrade}>{st.synchrony_grade || "MISSING"}</span>

      <div className={styles.deltaCell}>
        <div className={styles.deltaTrack}>
          <div className={styles.deltaFill} data-over={delta != null && delta > MAX_DISPLAY_DELTA_MS ? "true" : "false"} style={{ width: `${barPct}%` }} />
        </div>
        <span className={styles.deltaText}>{delta != null ? `${delta.toFixed(1)} ms` : "—"}</span>
      </div>

      <EvidenceBadge value={st.telemetry_status || "UNAVAILABLE"} />
    </div>
  );
}
