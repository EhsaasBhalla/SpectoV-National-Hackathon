import { ArrowLeft, ArrowRight, Lock, Mail } from "lucide-react";
import { Link, useNavigate } from "react-router-dom";

import { ProductBrand } from "../../components/ProductBrand/ProductBrand.jsx";
import { SensorConstellation } from "../../components/SensorConstellation/SensorConstellation.jsx";
import { CHALLENGE_LABEL, PRODUCT_TAGLINE, SENSOR_IDS, SENSOR_SHORT_LABELS } from "../../utils/sensorState.js";
import styles from "./LoginPage.module.css";

const DEMO_SENSORS = SENSOR_IDS.map((id) => ({
  id,
  label: SENSOR_SHORT_LABELS[id],
  state: "healthy",
  statusLabel: "Ready",
}));

export function LoginPage() {
  const navigate = useNavigate();

  return (
    <div className={styles.layout}>
      <div className={styles.artColumn}>
        <div className={styles.artHead}>
          <span className={styles.challengeTag}>{CHALLENGE_LABEL}</span>
          <h2>One core. Changing evidence.</h2>
          <p>Inspect how multimodal intelligence responds when signals degrade, disappear, and return.</p>
        </div>
        <div className={styles.constellationBox}>
          <SensorConstellation sensors={DEMO_SENSORS} interactive={false} showLegend={false} />
        </div>
        <p className={styles.quote}>{PRODUCT_TAGLINE}</p>
      </div>

      <div className={`${styles.panelColumn} sf-animate-enter`}>
        <Link to="/" className={styles.brandLink} aria-label="Back to INFERA platform overview">
          <ProductBrand />
        </Link>

        <div className={styles.headingBlock}>
          <span className="sf-eyebrow">Demo console access</span>
          <h1 className={styles.title}>Enter the observatory.</h1>
          <p className={styles.hint}>Inspect synchronized replay streams, sensor health, calibration, and Neon DB trails.</p>
        </div>

        <form
          className={styles.form}
          noValidate
          onSubmit={(event) => {
            event.preventDefault();
            navigate("/overview");
          }}
        >
          <label className={styles.field}>
            <span>Operator Email</span>
            <div className={styles.inputRow}>
              <Mail size={16} aria-hidden="true" />
              <input type="email" name="email" autoComplete="email" placeholder="operator@infera.local" />
            </div>
          </label>

          <label className={styles.field}>
            <span>Passphrase</span>
            <div className={styles.inputRow}>
              <Lock size={16} aria-hidden="true" />
              <input type="password" name="password" autoComplete="current-password" placeholder="••••••••" />
            </div>
          </label>

          <button type="submit" className="sf-btn-primary">
            <span>Enter Console</span>
            <ArrowRight size={16} aria-hidden="true" />
          </button>
        </form>

        <p className={styles.demoNote}>
          Demo access — no credentials are checked or stored in the browser; protected model swaps prompt runtime admin
          tokens separately inside Model Manager.
        </p>

        <Link to="/" className={styles.backLink}>
          <ArrowLeft size={14} aria-hidden="true" />
          <span>Back to platform home</span>
        </Link>
      </div>
    </div>
  );
}
