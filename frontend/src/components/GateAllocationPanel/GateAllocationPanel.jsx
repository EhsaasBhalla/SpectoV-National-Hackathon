import { useDomainConfig } from "../../state/InferaContext.jsx";
import { EvidenceBadge } from "../EvidenceBadge/EvidenceBadge.jsx";
import { normalizeSensorState } from "../../utils/sensorState.js";
import styles from "./GateAllocationPanel.module.css";

function _signedDelta(value) {
  if (Math.abs(value) < 0.005) return "0.00";
  const sign = value > 0 ? "+" : "";
  return `${sign}${value.toFixed(2)}`;
}

export function GateAllocationPanel({
  sensorStatus,
  baselineSensorStatus = null,
  title = "Learned Gate Allocation (α_m)",
}) {
  const domain = useDomainConfig();
  const activeMap = sensorStatus || {};
  const hasBaseline = Boolean(baselineSensorStatus && Object.keys(baselineSensorStatus).length > 0);
  const sensorList =
    domain.sensorOrder.length > 0 ? domain.sensorOrder : Object.keys(activeMap);

  return (
    <div className={styles.wrap} aria-label={title}>
      <div className={styles.list}>
        {sensorList.map((sid) => {
          const st = activeMap[sid] || {};
          const baseSt = baselineSensorStatus?.[sid] || {};
          const modW = Math.max(0, Math.min(1, Number(st.gate_weight ?? 0)));
          const baseW = Math.max(0, Math.min(1, Number(baseSt.gate_weight ?? 0)));
          const delta = modW - baseW;
          const normState = normalizeSensorState(st.state);

          return (
            <div key={sid} className={styles.row} style={{ "--sensor-c": domain.getSensorColor(sid) }}>
              <div className={styles.sensorMeta}>
                <span className={styles.dot} aria-hidden="true" />
                <div>
                  <div className={styles.sensorName}>{domain.getSensorLabel(sid)}</div>
                  <div className={styles.stateLine}>
                    <span className="sf-badge" data-tone={normState}>
                      {st.state || "UNKNOWN"}
                    </span>
                    <EvidenceBadge value={st.information_state || st.telemetry_status || "UNAVAILABLE"} />
                  </div>
                </div>
              </div>

              <div className={styles.barsCol}>
                {hasBaseline ? (
                  <div className={styles.barPair}>
                    <div className={styles.barMeta}>
                      <span className={styles.dimLabel}>Baseline α</span>
                      <span className={styles.numVal}>{baseW.toFixed(3)}</span>
                    </div>
                    <div className={styles.track}>
                      <div className={styles.baseFill} style={{ width: `${Math.round(baseW * 100)}%` }} />
                    </div>
                  </div>
                ) : null}

                <div className={styles.barPair}>
                  <div className={styles.barMeta}>
                    <span className={styles.dimLabel}>{hasBaseline ? "Modified α" : "Gate Weight α"}</span>
                    <span className={styles.numVal}>{modW.toFixed(3)}</span>
                  </div>
                  <div className={styles.track}>
                    <div className={styles.modFill} style={{ width: `${Math.round(modW * 100)}%` }} />
                  </div>
                </div>
              </div>

              <div className={styles.deltaCol}>
                {hasBaseline ? (
                  <span
                    className={styles.deltaPill}
                    data-dir={delta > 0.005 ? "up" : delta < -0.005 ? "down" : "flat"}
                  >
                    Δ {_signedDelta(delta)}
                  </span>
                ) : (
                  <span className={styles.qualityNote}>q={Number(st.quality ?? 0).toFixed(2)}</span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
