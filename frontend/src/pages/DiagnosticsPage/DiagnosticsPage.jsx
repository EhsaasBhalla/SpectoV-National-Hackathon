import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  AlertTriangle,
  Cpu,
  Database,
  Lock,
  RefreshCw,
  Server,
  ShieldCheck,
} from "lucide-react";

import { fetchModelAudit } from "../../api/models.js";
import { useInfera } from "../../state/InferaContext.jsx";
import styles from "./DiagnosticsPage.module.css";

export function DiagnosticsPage() {
  const { health, drives, samples, runs, error, loading, refreshConnection } = useInfera();
  const [auditEvents, setAuditEvents] = useState([]);
  const [auditLoading, setAuditLoading] = useState(true);
  const [auditError, setAuditError] = useState(null);

  const loadAudit = useCallback(async () => {
    setAuditLoading(true);
    setAuditError(null);
    try {
      const res = await fetchModelAudit(30);
      setAuditEvents(res?.events || []);
    } catch (err) {
      if (err?.name !== "AbortError") {
        setAuditError(err?.message || "Unable to fetch model audit log.");
      }
    } finally {
      setAuditLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    setAuditLoading(true);
    setAuditError(null);
    fetchModelAudit(30)
      .then((res) => {
        if (active) setAuditEvents(res?.events || []);
      })
      .catch((err) => {
        if (active && err?.name !== "AbortError") {
          setAuditError(err?.message || "Unable to fetch model audit log.");
        }
      })
      .finally(() => {
        if (active) setAuditLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const db = health?.database || {};
  const wb = health?.wandb || {};
  const auth = health?.auth || {};
  const budget = health?.budget || {};

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">System Health, Budget &amp; Sanitized State</span>
          <h1 className={styles.title}>System Diagnostics &amp; Runtime Audit</h1>
          <p className={styles.subtitle}>
            Verify backend readiness, Neon PostgreSQL connectivity, deploy profile resource limits, sanitized W&amp;B
            fallback configuration, and persisted security audit logs.
          </p>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "0.55rem" }}>
          <nav className="sf-subnav" aria-label="Models and Runtime views">
            <Link to="/models" className="sf-subtab">
              Models &amp; Shadow Arena
            </Link>
            <Link to="/diagnostics" className="sf-subtab-active">
              Runtime &amp; DB Health
            </Link>
          </nav>
          <button
            type="button"
            className="sf-btn-primary"
            onClick={() => {
              void refreshConnection();
              void loadAudit();
            }}
            disabled={loading}
          >
            <RefreshCw size={14} aria-hidden="true" />
            <span>{loading ? "Syncing..." : "Re-Run Health Check"}</span>
          </button>
        </div>
      </div>

      {(error || auditError) && (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{error || auditError}</span>
        </div>
      )}

      {health?.last_error ? (
        <div className={styles.warnBanner} role="status">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>
            <strong>Last Provider / Model Diagnostic:</strong> {health.last_error}
          </span>
        </div>
      ) : null}

      {/* Component Readiness Matrix */}
      <section className={styles.diagGrid} aria-label="Subsystem diagnostic checks">
        <article className="sf-card">
          <div className={styles.cardTop}>
            <span className="sf-data-label">Flask Runtime</span>
            <Server size={15} className={styles.teal} aria-hidden="true" />
          </div>
          <div className={styles.bigVal}>{health?.status ? String(health.status).toUpperCase() : "OFFLINE"}</div>
          <ul className={styles.kvList}>
            <li>API Ready: {String(Boolean(health?.api_ready))}</li>
            <li>Replay Available: {String(Boolean(health?.replay_available))}</li>
            <li>Indexed Drives / Runs: {drives.length} / {runs.length}</li>
            <li>Active Drive Frames: {samples.length}</li>
          </ul>
        </article>

        <article className="sf-card">
          <div className={styles.cardTop}>
            <span className="sf-data-label">Database Persistence</span>
            <Database size={15} className={styles.teal} aria-hidden="true" />
          </div>
          <div className={styles.bigVal}>{db.connected ? String(db.mode).toUpperCase() : "DISCONNECTED"}</div>
          <ul className={styles.kvList}>
            <li>Dialect: {db.dialect || "—"}</li>
            <li>Target: {db.summary_label || db.target_masked || "—"}</li>
            <li>SQLite Fallback: {String(Boolean(db.fallback_to_sqlite))}</li>
            <li>Pool Pre-Ping: {String(Boolean(db.pool_pre_ping))}</li>
          </ul>
        </article>

        <article className="sf-card">
          <div className={styles.cardTop}>
            <span className="sf-data-label">W&amp;B Registry Status</span>
            <Cpu size={15} className={styles.blue} aria-hidden="true" />
          </div>
          <div className={styles.bigVal}>{wb.enabled ? "W&B ENABLED" : "LOCAL PROVIDER"}</div>
          <ul className={styles.kvList}>
            <li>Project / Artifact: {wb.project || "infera"} / {wb.artifact_name || "infera-model"}</li>
            <li>Configured Ref: {wb.configured_ref || "candidate"}</li>
            <li>API Key Configured: {String(Boolean(wb.api_key_configured))}</li>
            <li>Allow Latest: {String(Boolean(wb.allow_latest))} · Fallback: {String(Boolean(wb.fallback_enabled))}</li>
          </ul>
        </article>

        <article className="sf-card">
          <div className={styles.cardTop}>
            <span className="sf-data-label">Security &amp; Rate Guard</span>
            <Lock size={15} className={styles.brass} aria-hidden="true" />
          </div>
          <div className={styles.bigVal}>{String(auth.mode || "unknown").toUpperCase()}</div>
          <ul className={styles.kvList}>
            <li>Admin Token Configured: {String(Boolean(auth.admin_token_configured))}</li>
            <li>Admin Rate Limit: {auth.rate_limit_per_min ?? "—"} req/min</li>
            <li>Model Source: {health?.model_source || "unknown"}</li>
          </ul>
        </article>

        <article className="sf-card">
          <div className={styles.cardTop}>
            <span className="sf-data-label">Deploy Profile Budget</span>
            <Activity size={15} className={styles.brass} aria-hidden="true" />
          </div>
          <div className={styles.bigVal}>{String(health?.deploy_profile || "standard").toUpperCase()}</div>
          <ul className={styles.kvList}>
            <li>Rollback Cache: {budget.keep_live_rollback_in_memory ? "In-Memory" : "Lazy Disk Reload"}</li>
            <li>Shard / Preview LRU: {budget.replay_shard_lru_max ?? "—"} / {budget.preview_lru_max ?? "—"}</li>
            <li>Torch Threads: {budget.torch_num_threads ?? "—"}</li>
            <li>Max Recovery / Retention: {budget.max_recovery_steps ?? "—"} / {budget.run_retention_limit ?? "—"}</li>
          </ul>
        </article>

        <article className="sf-card">
          <div className={styles.cardTop}>
            <span className="sf-data-label">Model Contract Guard</span>
            <ShieldCheck size={15} className={styles.teal} aria-hidden="true" />
          </div>
          <div className={styles.bigVal}>{health?.model_ready ? "VERIFIED" : "UNLOADED"}</div>
          <ul className={styles.kvList}>
            <li>Active Ref: {health?.active_model?.model_ref || "none"}</li>
            <li>Calibration Ref: {health?.active_model?.calibration_ref || "none"}</li>
            <li>Contract Version: {health?.active_model?.contract_version || "none"}</li>
          </ul>
        </article>
      </section>

      {/* Persisted Audit Events */}
      <article className="sf-card">
        <h2 className={styles.cardTitle}>Recent Registry &amp; Security Audit Events ({auditEvents.length})</h2>
        {auditLoading && auditEvents.length === 0 ? (
          <div className={styles.emptyBox}>Loading persisted model &amp; security audit trail...</div>
        ) : auditEvents.length === 0 ? (
          <div className={styles.emptyBox}>No audit events logged yet.</div>
        ) : (
          <div className="sf-table-wrap">
            <table className="sf-table">
              <thead>
                <tr>
                  <th>Action</th>
                  <th>Reference</th>
                  <th>Actor</th>
                  <th>Status</th>
                  <th>Detail</th>
                </tr>
              </thead>
              <tbody>
                {auditEvents.map((ev, idx) => (
                  <tr key={ev.id || `${ev.action}-${idx}`}>
                    <td className="sf-mono">{ev.action}</td>
                    <td className="sf-mono">{ev.reference || "—"}</td>
                    <td className="sf-mono">{ev.actor || "system"}</td>
                    <td>
                      <span
                        className="sf-badge"
                        data-tone={ev.status === "REJECTED" ? "abstained" : "healthy"}
                      >
                        {ev.status}
                      </span>
                    </td>
                    <td>{ev.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </article>

      {health ? (
        <details className={styles.devDrawer}>
          <summary className={styles.devSummary}>Raw Sanitized /api/v1/health Payload (Developer Inspector)</summary>
          <pre className={styles.devPre}>{JSON.stringify(health, null, 2)}</pre>
        </details>
      ) : null}
    </div>
  );
}
