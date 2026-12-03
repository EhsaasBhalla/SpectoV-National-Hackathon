import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  KeyRound,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
} from "lucide-react";

import {
  activateModel,
  fetchActiveModel,
  fetchModelAudit,
  fetchModels,
  refreshModel,
  rollbackModel,
} from "../../api/models.js";
import { useInfera } from "../../state/InferaContext.jsx";
import styles from "./ModelManagerPage.module.css";

export function ModelManagerPage() {
  const { health, adminToken, setAdminToken, refreshConnection, error } = useInfera();

  const [catalog, setCatalog] = useState(null);
  const [activeInfo, setActiveInfo] = useState(null);
  const [auditEvents, setAuditEvents] = useState([]);
  const [loading, setLoading] = useState(true);
  const [busyAction, setBusyAction] = useState("");
  const [feedback, setFeedback] = useState(null);
  const [tokenDraft, setTokenDraft] = useState("");
  const [customRef, setCustomRef] = useState("production");

  const loadRegistry = useCallback(async (signal) => {
    setLoading(true);
    try {
      const [mRes, aRes, auditRes] = await Promise.all([
        fetchModels(signal),
        fetchActiveModel(signal),
        fetchModelAudit(25, signal),
      ]);
      if (signal?.aborted) return;
      setCatalog(mRes);
      setActiveInfo(aRes);
      setAuditEvents(auditRes?.events || []);
    } catch (err) {
      if (err?.name !== "AbortError") {
        setFeedback({ kind: "error", text: err?.message || "Failed loading model registry catalog." });
      }
    } finally {
      if (!signal?.aborted) setLoading(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadRegistry(controller.signal);
    return () => controller.abort();
  }, [loadRegistry]);

  const handleAdminAction = async (label, fn) => {
    setBusyAction(label);
    setFeedback(null);
    try {
      const res = await fn();
      setFeedback({
        kind: "success",
        text: `${label} succeeded (${res?.active_model?.model_ref || res?.status || "updated"}).`,
      });
      await Promise.all([loadRegistry(), refreshConnection()]);
    } catch (err) {
      const code = err?.status ? `[HTTP ${err.status}] ` : "";
      setFeedback({
        kind: "error",
        text: `${code}${err?.message || `${label} failed.`}`,
      });
      // Reload audit table so rejected attempts (401/403/422) appear immediately
      try {
        const auditRes = await fetchModelAudit(25);
        setAuditEvents(auditRes?.events || []);
      } catch {
        // Ignore secondary audit refresh failure cleanly
      }
    } finally {
      setBusyAction("");
    }
  };

  const activeModel = activeInfo?.active_model || catalog?.active_model || health?.active_model;
  const models = Array.isArray(catalog?.models) ? catalog.models : [];
  const canRollback = Boolean(catalog?.can_rollback);
  const requiresToken = Boolean(health?.permissions?.requires_admin_token || health?.auth?.mode === "token");
  const allowedRefs = health?.wandb?.allowed_refs || ["production", "best-validation", "candidate", "staging"];

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">Safe Registry, Hot-Swap &amp; Rollback</span>
          <h1 className={styles.title}>Model Registry &amp; Version Manager</h1>
          <p className={styles.subtitle}>
            Inspect the active pinned model artifact, configure runtime operator authorization cleanly in browser
            session memory, activate approved W&amp;B/local references, or roll back safely.
          </p>
        </div>

        <div className={styles.headerActions}>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() => void handleAdminAction("Refresh Default Alias", () => refreshModel())}
            disabled={Boolean(busyAction)}
          >
            <RefreshCw size={14} aria-hidden="true" />
            <span>{busyAction === "Refresh Default Alias" ? "Refreshing..." : "Refresh Alias"}</span>
          </button>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() => void handleAdminAction("Rollback Model", () => rollbackModel())}
            disabled={!canRollback || Boolean(busyAction)}
          >
            <RotateCcw size={14} aria-hidden="true" />
            <span>{busyAction === "Rollback Model" ? "Rolling back..." : "Rollback Previous"}</span>
          </button>
        </div>
      </div>

      {error ? (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{error}</span>
        </div>
      ) : null}

      {feedback ? (
        <div
          className={feedback.kind === "success" ? styles.successBanner : styles.errorBanner}
          role={feedback.kind === "error" ? "alert" : "status"}
        >
          {feedback.kind === "success" ? (
            <CheckCircle2 size={16} aria-hidden="true" />
          ) : (
            <AlertTriangle size={16} aria-hidden="true" />
          )}
          <span>{feedback.text}</span>
        </div>
      ) : null}

      {/* Runtime Admin Token Drawer & Active Model Bundle */}
      <section className={styles.twoColGrid}>
        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Operator Authorization (Session-Only)</h2>
              <p className={styles.cardNote}>
                Server Auth Mode: <strong>{health?.auth?.mode || "unknown"}</strong> · Held strictly in{" "}
                <code className="sf-mono">sessionStorage</code> (zero <code className="sf-mono">VITE_*</code> secrets)
              </p>
            </div>
            <span className="sf-badge" data-tone={adminToken ? "healthy" : requiresToken ? "degraded" : "inferred"}>
              <KeyRound size={11} aria-hidden="true" />
              <span>{adminToken ? "Session Token Loaded" : requiresToken ? "Token Required" : "Local Dev Mode"}</span>
            </span>
          </div>

          <form
            className={styles.tokenForm}
            onSubmit={(e) => {
              e.preventDefault();
              setAdminToken(tokenDraft);
              setTokenDraft("");
              setFeedback({ kind: "success", text: "Operator session token saved in browser sessionStorage." });
            }}
          >
            <div className={styles.tokenRow}>
              <input
                type="password"
                className="sf-input"
                placeholder="Enter runtime X-Admin-Token..."
                aria-label="Runtime Admin Token"
                value={tokenDraft}
                onChange={(e) => setTokenDraft(e.target.value)}
              />
              <button type="submit" className="sf-btn-primary" disabled={!tokenDraft.trim()}>
                Save Token
              </button>
              <button
                type="button"
                className="sf-btn-ghost"
                disabled={!adminToken}
                onClick={() => {
                  setAdminToken("");
                  setFeedback({ kind: "success", text: "Session admin token cleared." });
                }}
              >
                Clear
              </button>
            </div>
          </form>
        </article>

        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Active Model Bundle</h2>
              <p className={styles.cardNote}>
                Source: {activeInfo?.model_source || catalog?.model_source || "unknown"} · Rollback Strategy:{" "}
                {catalog?.rollback_mode || "in_memory"}
              </p>
            </div>
            <span className="sf-badge" data-tone={activeInfo?.ready ? "healthy" : "malformed"}>
              <Cpu size={11} aria-hidden="true" />
              <span>{activeInfo?.ready ? "READY" : "STANDBY"}</span>
            </span>
          </div>

          {activeModel ? (
            <div className={styles.metaGrid}>
              <div>
                <span className="sf-data-label">Model Ref</span>
                <div className={styles.metaVal}>{activeModel.model_ref}</div>
              </div>
              <div>
                <span className="sf-data-label">Calibration Ref</span>
                <div className={styles.metaVal}>{activeModel.calibration_ref || "—"}</div>
              </div>
              <div>
                <span className="sf-data-label">Version / Digest</span>
                <div className={styles.metaVal}>
                  {activeModel.version || "—"} · {String(activeModel.digest || "").slice(0, 12) || "—"}
                </div>
              </div>
              <div>
                <span className="sf-data-label">Contract / Profiles</span>
                <div className={styles.metaVal}>
                  {activeModel.contract_version || "—"} · {(activeModel.dataset_profiles || []).join(", ") || "—"}
                </div>
              </div>
            </div>
          ) : (
            <div className={styles.emptyBox}>
              Model runtime is currently in non-crashing standby (`degraded_unloaded`).
            </div>
          )}

          {activeModel?.runtime_note ? <p className={styles.runtimeNote}>{activeModel.runtime_note}</p> : null}
        </article>
      </section>

      {/* Approved Artifact Selector & Candidate Catalog */}
      <article className="sf-card">
        <div className={styles.cardHead}>
          <div>
            <h2 className={styles.cardTitle}>Approved Artifact Catalog &amp; Activation</h2>
            <p className={styles.cardNote}>
              Allowed references: {allowedRefs.join(", ")} (`latest` rejected unless explicitly allowed)
            </p>
          </div>

          <div className={styles.customForm}>
            <select
              className="sf-select"
              aria-label="Select approved model reference"
              value={customRef}
              onChange={(e) => setCustomRef(e.target.value)}
            >
              {allowedRefs.map((ref) => (
                <option key={ref} value={ref}>
                  {ref}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="sf-btn-primary"
              disabled={Boolean(busyAction)}
              onClick={() =>
                void handleAdminAction(`Activate ${customRef}`, () =>
                  activateModel({
                    artifact_name: activeModel?.artifact_name || health?.wandb?.artifact_name || "infera-model",
                    reference: customRef,
                  }),
                )
              }
            >
              <ShieldCheck size={14} aria-hidden="true" />
              <span>{busyAction === `Activate ${customRef}` ? "Switching..." : "Activate Reference"}</span>
            </button>
          </div>
        </div>

        {loading && models.length === 0 ? (
          <div className={styles.emptyBox}>Loading artifact catalog...</div>
        ) : models.length === 0 ? (
          <div className={styles.emptyBox}>No candidate artifacts enumerated by active provider.</div>
        ) : (
          <div className="sf-table-wrap">
            <table className="sf-table">
              <thead>
                <tr>
                  <th>Artifact</th>
                  <th>Reference</th>
                  <th>Version</th>
                  <th>Source</th>
                  <th>Status</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {models.map((m, idx) => {
                  const ref = m.reference || m.version;
                  const isAct = Boolean(m.active || m.is_active);
                  return (
                    <tr key={`${m.artifact_name}-${ref}-${idx}`}>
                      <td className="sf-mono">{m.artifact_name}</td>
                      <td className="sf-mono">{ref}</td>
                      <td className="sf-mono">{m.version || "—"}</td>
                      <td className="sf-mono">{m.source_kind || "local"}</td>
                      <td>
                        <span className="sf-badge" data-tone={isAct ? "healthy" : "unknown"}>
                          {isAct ? "ACTIVE" : "AVAILABLE"}
                        </span>
                      </td>
                      <td>
                        <button
                          type="button"
                          className="sf-btn-ghost"
                          disabled={Boolean(busyAction)}
                          onClick={() =>
                            void handleAdminAction(`Activate ${ref}`, () =>
                              activateModel({ artifact_name: m.artifact_name, reference: ref }),
                            )
                          }
                        >
                          {isAct ? "Re-verify" : "Activate"}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </article>

      {/* Model Audit Log */}
      <article className="sf-card">
        <div className={styles.cardHead}>
          <div>
            <h2 className={styles.cardTitle}>Model Switching &amp; Security Audit Trail</h2>
            <p className={styles.cardNote}>Loaded from GET /api/v1/models/audit</p>
          </div>
        </div>

        {auditEvents.length === 0 ? (
          <div className={styles.emptyBox}>No model activation or security events recorded yet.</div>
        ) : (
          <div className="sf-table-wrap">
            <table className="sf-table">
              <thead>
                <tr>
                  <th>Action</th>
                  <th>Reference</th>
                  <th>Actor</th>
                  <th>Status</th>
                  <th>Source</th>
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
                        data-tone={ev.status === "REJECTED" ? "abstained" : ev.status === "ACTIVATED" ? "healthy" : "degraded"}
                      >
                        {ev.status}
                      </span>
                    </td>
                    <td className="sf-mono">{ev.source_kind}</td>
                    <td>{ev.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </article>
    </div>
  );
}
