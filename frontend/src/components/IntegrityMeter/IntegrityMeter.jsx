import styles from "./IntegrityMeter.module.css";

export function IntegrityMeter({ armed = 0, total = 6 }) {
  const safeTotal = Math.max(0, Number(total) || 0);
  const safeArmed = Math.max(0, Math.min(safeTotal || 6, Number(armed) || 0));
  const pct = safeTotal === 0 ? 0 : safeArmed / safeTotal;
  const radius = 42;
  const circumference = 2 * Math.PI * radius;

  let tier = "NONE REQUESTED";
  if (pct === 1) tier = "ALL REQUESTED";
  else if (pct >= 0.66) tier = "PARTIAL REQUEST";
  else if (pct > 0) tier = "LOW INPUT";

  return (
    <div className={styles.meter} data-tier={tier}>
      <svg viewBox="0 0 100 100" className={styles.svg} aria-hidden="true">
        <circle cx="50" cy="50" r={radius} className={styles.track} />
        <circle
          cx="50"
          cy="50"
          r={radius}
          className={styles.fill}
          strokeDasharray={circumference}
          strokeDashoffset={circumference * (1 - pct)}
        />
      </svg>
      <div className={styles.center}>
        <span className={styles.value}>
          {safeArmed}/{safeTotal}
        </span>
        <span className={styles.tier}>{tier}</span>
      </div>
    </div>
  );
}
