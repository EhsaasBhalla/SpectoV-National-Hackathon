import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, ArrowUpRight, CheckCircle2, Layers, ShieldCheck } from "lucide-react";

import { fetchActiveModel } from "../../api/models.js";
import { useInfera } from "../../state/InferaContext.jsx";
import styles from "./ProfilesPage.module.css";

function _formatStreamContract(dims) {
  if (Array.isArray(dims)) return dims.join("×");
  if (!dims || typeof dims !== "object") return String(dims ?? "—");
  if (Array.isArray(dims.shape)) return dims.shape.join("×");

  const parts = [];
  if (Array.isArray(dims.size)) {
    parts.push(`${dims.size.join("×")}${dims.mode ? ` ${dims.mode}` : ""}`);
  }
  if (dims.schema && typeof dims.schema === "object") {
    const ch = Array.isArray(dims.schema.fields) ? `${dims.schema.fields.length}ch` : "";
    const pts = dims.schema.points != null ? `${Number(dims.schema.points).toLocaleString()} pts` : "";
    const joined = [ch, pts].filter(Boolean).join(" · ");
    if (joined) parts.push(joined);
  }
  if (dims.format) parts.push(String(dims.format));
  else if (dims.ext) parts.push(String(dims.ext));
  if (dims.status) parts.push(String(dims.status));
  if (dims.count != null) parts.push(`n=${Number(dims.count).toLocaleString()}`);
  return parts.length > 0 ? parts.join(" · ") : String(dims.folder || "declared");
}

export function ProfilesPage() {
  const { datasets, domainConfig, drives, health, error, setSelectedDriveId } = useInfera();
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

  const profiles = domainConfig.datasetProfiles;
  const sensorIds = domainConfig.sensorOrder;
  const activeContract = activeModelInfo?.active_model || health?.active_model;
  const supportedByModel = activeContract?.dataset_profiles || [];
  const sensorSchema = datasets?.sensor_schema || {};
  const healthThresh = datasets?.health_thresholds || {};
  const modelCfg = datasets?.model_config || {};
  const schemaEntries = Object.entries(sensorSchema);
  const seqLabel = domainConfig.terminology.sequence_label || "Drive";

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">Audited Schema &amp; Experiment Boundaries</span>
          <h1 className={styles.title}>Dataset Profiles &amp; Alignment Compatibility</h1>
          <p className={styles.subtitle}>
            Inspect synchronization profiles ({domainConfig.displayName}), active model contract compatibility, label
            provenance caveats, and per-{seqLabel.toLowerCase()} sensor coverage.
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
      <section className={styles.profileGrid} aria-label={`${domainConfig.domainId} dataset profile cards`}>
        {domainConfig.profileCards.map((card, cardIdx) => {
          const isCompat = supportedByModel.includes(card.id) || profiles.includes(card.id);
          const badgeTone = cardIdx === 0 ? (isCompat ? "healthy" : "unknown") : supportedByModel.includes(card.id) ? "inferred" : card.badge_tone || "degraded";
          const streamsList = Array.isArray(card.streams) && card.streams.length > 0 ? card.streams : sensorIds;
          return (
            <article key={card.id || card.title} className="sf-card">
              <div className={styles.cardTop}>
                <div>
                  <span className="sf-data-label">{card.eyebrow || `Profile · ${domainConfig.domainId}`}</span>
                  <h2 className={styles.cardTitle}>{card.title || card.id}</h2>
                </div>
                <span className="sf-badge" data-tone={badgeTone}>
                  {cardIdx === 0 ? <CheckCircle2 size={12} aria-hidden="true" /> : <Layers size={12} aria-hidden="true" />}
                  <span>{card.badge_text || "Model Compatible"}</span>
                </span>
              </div>
              <p className={styles.cardCopy}>{card.description}</p>
              <div className={styles.streamRow}>
                {streamsList.map((s) => (
                  <span key={s} className={styles.streamTag}>
                    {domainConfig.getSensorShortLabel(s)}
                  </span>
                ))}
              </div>
            </article>
          );
        })}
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
          <div>
            <span className="sf-data-label">Tensor &amp; Fusion Contract</span>
            <div className={styles.metaVal}>
              {modelCfg.image_size != null
                ? `${modelCfg.image_size}×${modelCfg.image_size} · ${modelCfg.rgb_backbone || "backbone"} + ${modelCfg.thermal_backbone || "thermal"} (${modelCfg.fusion_mode || "fusion"})`
                : "—"}
            </div>
          </div>
          <div>
            <span className="sf-data-label">Health &amp; Recovery Thresholds</span>
            <div className={styles.metaVal}>
              {healthThresh.recovery_valid_samples_K != null || healthThresh.max_rgb_hf_mad != null
                ? `RGB MAD ≤ ${healthThresh.max_rgb_hf_mad ?? "—"} · Thermal MAD ≤ ${healthThresh.max_thermal_hf_mad ?? "—"} · K = ${healthThresh.recovery_valid_samples_K ?? "—"}`
                : "—"}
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
                  <th>{seqLabel} ID</th>
                  <th>Samples</th>
                  <th>Splits</th>
                  <th>Full-Sync Fraction</th>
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
                        {sensorIds.map((s) => {
                          const frac = d.sensor_coverage?.[s] ?? 0;
                          return (
                            <span key={s} className={styles.covChip} data-active={frac > 0 ? "true" : "false"}>
                              {domainConfig.getSensorShortLabel(s)} {Math.round(frac * 100)}%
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
                        <span>{domainConfig.terminology.sample_label_plural || "Frames"}</span>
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
                  <th>{seqLabel} Profile Key</th>
                  <th>Declared Stream Shapes</th>
                </tr>
              </thead>
              <tbody>
                {schemaEntries.map(([drv, spec]) => (
                  <tr key={drv}>
                    <td className="sf-mono">{drv}</td>
                    <td>
                      <div className={styles.covList}>
                        {spec && typeof spec === "object" && !Array.isArray(spec) ? (
                          typeof spec.status === "string" || typeof spec.format === "string" ? (
                            <span className={styles.covChip} data-active="true">
                              {_formatStreamContract(spec)}
                            </span>
                          ) : (
                            Object.entries(spec).map(([stream, dims]) => {
                              const label = domainConfig.getSensorShortLabel(stream);
                              return (
                                <span key={stream} className={styles.covChip} data-active="true">
                                  {label} · {_formatStreamContract(dims)}
                                </span>
                              );
                            })
                          )
                        ) : (
                          <span className={styles.covChip}>{_formatStreamContract(spec)}</span>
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
