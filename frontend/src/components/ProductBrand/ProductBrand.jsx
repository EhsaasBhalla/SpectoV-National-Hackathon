import { PROJECT_NAME } from "../../utils/sensorState.js";
import styles from "./ProductBrand.module.css";

export function ProductBrand({ subtitle = "Adaptive Intelligence", compact = false, iconOnly = false }) {
  return (
    <div className={styles.brand}>
      <div className={compact ? `${styles.mark} ${styles.markCompact}` : styles.mark} aria-hidden="true">
        <svg width={compact ? 18 : 20} height={compact ? 18 : 20} viewBox="0 0 24 24" fill="none">
          <polygon points="12,2 21,7 21,17 12,22 3,17 3,7" stroke="currentColor" strokeWidth="1.8" />
          <polygon points="12,6 17,9 17,15 12,18 7,15 7,9" stroke="currentColor" strokeWidth="0.9" opacity="0.55" />
          <circle cx="12" cy="12" r="2.8" fill="currentColor" />
        </svg>
      </div>
      {!iconOnly ? (
        <div className={styles.copy}>
          <span className={styles.name}>{PROJECT_NAME}</span>
          {subtitle ? <span className={styles.subtitle}>{subtitle}</span> : null}
        </div>
      ) : null}
    </div>
  );
}
