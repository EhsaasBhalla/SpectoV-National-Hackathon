import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, ArrowUpRight, CheckCircle2, Layers, ShieldCheck } from "lucide-react";

import { fetchActiveModel } from "../../api/models.js";
import { useInfera } from "../../state/InferaContext.jsx";
import { SENSOR_IDS, SENSOR_SHORT_LABELS } from "../../utils/sensorState.js";
import styles from "./ProfilesPage.module.css";

export function ProfilesPage() {
  const { datasets, drives, health, error, setSelectedDriveId } = useInfera();
  const [activeModelInfo, setActiveModelInfo] = useState(null);

  useEffect(() => {
    let active = true;
    fetchActiveModel()
      .then((res) => {
        if (active) setActiveModelInfo(res);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const profiles = datasets?.dataset_profiles || ["cmht-core3", "cmht-exact6"];
  const activeContract = activeModelInfo?.active_model || health?.active_model;
  const supportedByModel = activeContract?.dataset_profiles || [];
  const sensorSchema = datasets?.sensor_schema || {};
  const schemaEntries = Object.entries(sensorSchema);

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">Audited Schema &amp; Experiment Boundaries</span>
          <h1 className={styles.title}>Dataset Profiles &amp; Alignment Compatibility</h1>
          <p className={styles.subtitle}>
            Inspect CMHT synchronization profiles, active model contract compatibility, label provenance caveats, and
            per-drive sensor coverage.
          </p>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "0.55rem" }}>
          <nav className="sf-subnav" aria-label="Evaluation and Data views">
            <Link to="/evaluation" className="sf-subtab">
              Benchmarks &amp; Policy
            </Link>
            <Link to="/profiles" className="sf-subtab-active">
              Dataset Contracts
            </Link>
          </nav>
          <span className="sf-badge" data-tone={activeModelInfo?.ready ? "healthy" : "unknown"}>
            <ShieldCheck size={12} aria-hidden="true" />
            <span>{activeContract?.contract_version || datasets?.contract_version || "infera-inference-v1"}</span>
          </span>
        </div>
      </div>

      {error ? (
        <div className={styles.warnBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{error}</span>
        </div>
      ) : null}

      <div className={styles.provenanceBanner}>
        <AlertTriangle size={16} className={styles.warnIcon} aria-hidden="true" />
        <div>
          <strong>Label & Evaluation Provenance Caveat:</strong>{" "}
          {datasets?.label_provenance ||
            "CMHT 2D/3D target counts originate from LiDAR-annotated 3D detections; exact-6 subset is evaluated strictly within-drive (dusk_clear_0)."}
        </div>
      </div>

      {/* Profile Compatibility Comparison */}
      <section className={styles.profileGrid} aria-label="CMHT dataset profile cards">
        <article className="sf-card">
          <div className={styles.cardTop}>
            <div>
              <span className="sf-data-label">Profile A · Cross-Drive Core</span>
              <h2 className={styles.cardTitle}>cmht-core3</h2>
            </div>
            <span className="sf-badge" data-tone={supportedByModel.includes("cmht-core3") || profiles.includes("cmht-core3") ? "healthy" : "unknown"}>
              <CheckCircle2 size={12} aria-hidden="true" />
              <span>Model Compatible</span>
            </span>
          </div>
          <p className={styles.cardCopy}>
            Uses synchronized RGB Camera, Thermal IR, and LiDAR 3D across held-out drives where camera/LiDAR timestamps
            pass strict alignment checks.
          </p>
          <div className={styles.streamRow}>
            {["rgb", "thermal", "lidar"].map((s) => (
              <span key={s} className={styles.streamTag}>
                {SENSOR_SHORT_LABELS[s]}
              </span>
            ))}
          </div>
        </article>

        <article className="sf-card">
          <div className={styles.cardTop}>
            <div>
              <span className="sf-data-label">Profile B · Within-Drive Subset</span>
              <h2 className={styles.cardTitle}>cmht-exact6</h2>
            </div>
            <span className="sf-badge" data-tone={supportedByModel.includes("cmht-exact6") ? "inferred" : "degraded"}>
              <Layers size={12} aria-hidden="true" />
              <span>Within-Drive Embargo</span>
            </span>
          </div>
          <p className={styles.cardCopy}>
            All six streams (RGB, Thermal, LiDAR, mmWave Radar, IMU, GPS) restricted strictly to exact-sync frames inside{" "}
            <code className="sf-mono">dusk_clear_0</code> using chronological embargo splits.
          </p>
          <div className={styles.streamRow}>
            {SENSOR_IDS.map((s) => (
              <span key={s} className={styles.streamTag}>
                {SENSOR_SHORT_LABELS[s]}
              </span>
            ))}
          </div>
        </article>
      </section>

      {/* Active Artifact Versions */}
      <section className={`sf-card ${styles.contractCard}`}>
        <h2 className={styles.sectionTitle}>Active Artifact & Target Schema</h2>
        <div className={styles.metaGrid}>
          <div>
            <span className="sf-data-label">Model Ref</span>
            <div className={styles.metaVal}>{activeContract?.model_ref || "Standby"}</div>
          </div>
          <div>
            <span className="sf-data-label">Architecture</span>
            <div className={styles.metaVal}>{activeContract?.architecture || "—"}</div>
          </div>
          <div>
            <span className="sf-data-label">Preprocess / Calib</span>
            <div className={styles.metaVal}>
              {datasets?.preprocess_version || "preprocess-v1"} · {datasets?.calibration_version || "calibration-v1"}
            </div>
          </div>
          <div>
            <span className="sf-data-label">Target Classes & Buckets</span>
            <div className={styles.metaVal}>
              {(datasets?.class_names || []).join(", ") || "—"} | {(datasets?.count_buckets || ["0", "1", "2+"]).join(" / ")}
            </div>
          </div>
        </div>
      </section>

      {/* Drive Coverage Table */}
      <section className="sf-card">
        <div className={styles.tableHead}>
          <div>
            <h2 className={styles.sectionTitle}>Audited Replay Drives & Sensor Eligibility</h2>
            <p className={styles.sectionNote}>Per-drive stream availability measured across audited replay frames</p>
          </div>
        </div>
        {drives.length === 0 ? (
          <div className={styles.emptyBox}>No audited replay drives indexed by backend.</div>
        ) : (
          <div className="sf-table-wrap">
            <table className="sf-table">
              <thead>
                <tr>
                  <th>Drive ID</th>
                  <th>Samples</th>
                  <th>Splits</th>
                  <th>Exact-6 Fraction</th>
                  <th>Recovery Clip</th>
                  <th>Per-Sensor Coverage</th>
                  <th>Inspect</th>
                </tr>
              </thead>
              <tbody>
                {drives.map((d) => (
                  <tr key={d.drive_id}>
                    <td className="sf-mono">{d.drive_id}</td>
                    <td className="sf-mono">{d.sample_count}</td>
                    <td className="sf-mono">{(d.splits || []).join(", ")}</td>
                    <td className="sf-mono">{Math.round((d.exact_six_fraction || 0) * 100)}%</td>
                    <td>
                      <span className="sf-badge" data-tone={d.has_recovery_clip ? "healthy" : "unknown"}>
                        {d.has_recovery_clip ? "YES" : "NO"}
                      </span>
                    </td>
                    <td>
                      <div className={styles.covList}>
                        {SENSOR_IDS.map((s) => {
                          const frac = d.sensor_coverage?.[s] ?? 0;
                          return (
                            <span key={s} className={styles.covChip} data-active={frac > 0 ? "true" : "false"}>
                              {SENSOR_SHORT_LABELS[s]} {Math.round(frac * 100)}%
                            </span>
                          );
                        })}
                      </div>
                    </td>
                    <td>
                      <Link
                        to="/sensor-monitor"
                        className="sf-btn-ghost"
                        onClick={() => setSelectedDriveId(d.drive_id)}
                      >
                        <span>Frames</span>
                        <ArrowUpRight size={13} aria-hidden="true" />
                      </Link>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Tensor Schema Matrix */}
      {schemaEntries.length > 0 ? (
        <section className="sf-card">
          <h2 className={styles.sectionTitle}>Declared Sensor Input Contract</h2>
          <div className="sf-table-wrap">
            <table className="sf-table">
              <thead>
                <tr>
                  <th>Drive Profile Key</th>
                  <th>Declared Stream Shapes</th>
                </tr>
              </thead>
              <tbody>
                {schemaEntries.map(([drv, spec]) => (
                  <tr key={drv}>
                    <td className="sf-mono">{drv}</td>
                    <td>
                      <div className={styles.covList}>
                        {spec && typeof spec === "object" ? (
                          Object.entries(spec).map(([stream, dims]) => {
                            const label = SENSOR_SHORT_LABELS[stream] || stream;
                            const shapeStr = Array.isArray(dims)
                              ? dims.join("×")
                              : dims && typeof dims === "object" && Array.isArray(dims.shape)
                                ? dims.shape.join("×")
                                : String(dims ?? "—");
                            return (
                              <span key={stream} className={styles.covChip} data-active="true">
                                {label} · {shapeStr}
                              </span>
                            );
                          })
                        ) : (
                          <span className={styles.covChip}>{String(spec ?? "—")}</span>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}
    </div>
  );
}
