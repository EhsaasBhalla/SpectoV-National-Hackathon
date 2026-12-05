import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  GitCompare,
  KeyRound,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
} from "lucide-react";

import {
  activateModel,
  compareModels,
  fetchActiveModel,
  fetchModelAudit,
  fetchModels,
  refreshModel,
  rollbackModel,
} from "../../api/models.js";
import { useInfera } from "../../state/InferaContext.jsx";
import { formatAuditActor } from "../../utils/sensorState.js";
import styles from "./ModelManagerPage.module.css";

export function ModelManagerPage() {
  const {
    health,
    domainConfig,
    adminToken,
    setAdminToken,
    selectedSampleId,
    samples,
    refreshConnection,
    error,
  } = useInfera();

  const [catalog, setCatalog] = useState(null);
  const [activeInfo, setActiveInfo] = useState(null);
  const [auditEvents, setAuditEvents] = useState([]);
  const [catalogLoading, setCatalogLoading] = useState(true);
  const [auditLoading, setAuditLoading] = useState(true);
  const [busyAction, setBusyAction] = useState("");
  const [feedback, setFeedback] = useState(null);
  const [tokenDraft, setTokenDraft] = useState("");
  const [customRef, setCustomRef] = useState("production");
  const [challengerRef, setChallengerRef] = useState("staging");
  const [compareScenario, setCompareScenario] = useState("clean");
  const [comparing, setComparing] = useState(false);
  const [compareResult, setCompareResult] = useState(null);

  const loadRegistry = useCallback(async (signal) => {
    setCatalogLoading(true);
    setAuditLoading(true);

    const catalogPromise = Promise.all([fetchModels(signal), fetchActiveModel(signal)])
      .then(([mRes, aRes]) => {
        if (signal?.aborted) return;
        setCatalog(mRes);
        setActiveInfo(aRes);
      })
      .catch((err) => {
        if (!signal?.aborted && err?.name !== "AbortError") {
          setFeedback({ kind: "error", text: err?.message || "Failed loading model registry catalog." });
        }
      })
      .finally(() => {
        if (!signal?.aborted) setCatalogLoading(false);
      });

    const auditPromise = fetchModelAudit(25, signal)
      .then((auditRes) => {
        if (signal?.aborted) return;
        setAuditEvents(auditRes?.events || []);
      })
      .catch(() => {
        // Keep registry functional even if slow database audit log fails or aborts
      })
      .finally(() => {
        if (!signal?.aborted) setAuditLoading(false);
      });

    await Promise.allSettled([catalogPromise, auditPromise]);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void loadRegistry(controller.signal);
    return () => {
      controller.abort();
    };
  }, [loadRegistry]);

  const handleRunComparison = async () => {
    const targetSample = selectedSampleId || samples?.[0]?.sample_id;
    setComparing(true);
    setFeedback(null);
    const matchedScenario = (domainConfig.compareScenarios || []).find((sc) => sc.id === compareScenario);
    const failureMask =
      matchedScenario?.failure_mask !== undefined
        ? matchedScenario.failure_mask || undefined
        : compareScenario === "drop_rgb"
          ? { rgb: true }
          : compareScenario === "drop_lidar"
            ? { lidar: true }
            : undefined;
    try {
      const res = await compareModels({
        sample_id: targetSample || undefined,
        artifact_name: activeModel?.artifact_name || health?.wandb?.artifact_name || "infera-model",
        challenger_ref: challengerRef,
        failure_mask: failureMask,
      });
      setCompareResult(res);
    } catch (err) {
      setFeedback({
        kind: "error",
        text: `${err?.status ? `[HTTP ${err.status}] ` : ""}${err?.message || "Model comparison failed."}`,
      });
    } finally {
      setComparing(false);
    }
  };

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
  const isReady = Boolean(activeInfo?.ready ?? health?.model_ready);
  const modelSource = activeInfo?.model_source || catalog?.model_source || health?.model_source || "local";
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
          <nav className="sf-subnav" aria-label="Models and Runtime views">
            <Link to="/models" className="sf-subtab-active">
              Models &amp; Shadow Arena
            </Link>
            <Link to="/diagnostics" className="sf-subtab">
              Runtime &amp; DB Health
            </Link>
          </nav>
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
                Registry Guard: <strong>{requiresToken ? "Admin Token Required" : "Local Operator Session"}</strong> · Held
                only for this active browser session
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
              setFeedback({ kind: "success", text: "Operator authorization token saved for this browser session." });
            }}
          >
            <div className={styles.tokenRow}>
              <input
                type="password"
                className="sf-input"
                placeholder="Enter operator token..."
                aria-label="Runtime Admin Token"
                value={tokenDraft}
                onChange={(e) => setTokenDraft(e.target.value)}
              />
              <div className={styles.tokenActions}>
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
            </div>
          </form>
        </article>

        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Active Model Bundle</h2>
              <p className={styles.cardNote}>
                Source: {modelSource} · Rollback Strategy:{" "}
                {catalog?.rollback_mode || "in_memory"}
              </p>
            </div>
            <span className="sf-badge" data-tone={isReady ? "healthy" : "malformed"}>
              <Cpu size={11} aria-hidden="true" />
              <span>{isReady ? "READY" : "STANDBY"}</span>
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
              Allowed channels: {allowedRefs.join(", ")} (unpinned latest tag blocked)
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

        {catalogLoading && models.length === 0 ? (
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

      {/* Champion vs Challenger Side-by-Side Comparison */}
      <article className="sf-card">
        <div className={styles.cardHead}>
          <div>
            <h2 className={styles.cardTitle}>Champion vs. Challenger Shadow Comparison</h2>
            <p className={styles.cardNote}>
              Verify candidate decision parity, latency, entropy H, and gate deltas against active runtime weights
              before promoting
            </p>
          </div>

          <div className={styles.customForm}>
            <select
              className="sf-select"
              aria-label="Challenger reference"
              value={challengerRef}
              onChange={(e) => setChallengerRef(e.target.value)}
            >
              {allowedRefs.map((ref) => (
                <option key={`ch-${ref}`} value={ref}>
                  {ref}
                </option>
              ))}
            </select>
            <select
              className="sf-select"
              aria-label="Comparison fault slice"
              value={compareScenario}
              onChange={(e) => setCompareScenario(e.target.value)}
            >
              {(domainConfig.compareScenarios || []).map((sc) => (
                <option key={sc.id} value={sc.id}>
                  {sc.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="sf-btn-ghost"
              disabled={comparing || !health?.model_ready}
              onClick={() => void handleRunComparison()}
            >
              <GitCompare size={14} aria-hidden="true" />
              <span>{comparing ? "Comparing..." : "Compare vs Active"}</span>
            </button>
          </div>
        </div>

        {!compareResult ? (
          <div className={styles.emptyBox}>
            Select a challenger alias and fault slice, then click <strong>Compare vs Active</strong> to inspect
            side-by-side calibration and gate behavior without mutating the live active bundle.
          </div>
        ) : (
          <div className={styles.compareBox}>
            <div className={styles.compareMetrics}>
              <div className={styles.compareSide}>
                <span className="sf-data-label">Active Champion</span>
                <div className={styles.metaVal}>{compareResult.active?.model_ref}</div>
                <div className="sf-mono">
                  {compareResult.active?.decision} · H={Number(compareResult.active?.uncertainty_score ?? 0).toFixed(4)}{" "}
                  · {compareResult.active?.latency_ms} ms
                </div>
              </div>
              <div className={styles.compareSide}>
                <span className="sf-data-label">Challenger Candidate</span>
                <div className={styles.metaVal}>{compareResult.challenger?.model_ref}</div>
                <div className="sf-mono">
                  {compareResult.challenger?.decision} · H=
                  {Number(compareResult.challenger?.uncertainty_score ?? 0).toFixed(4)} ·{" "}
                  {compareResult.challenger?.latency_ms} ms
                </div>
              </div>
              <div className={styles.compareSide}>
                <span className="sf-data-label">Observed Deltas (Sample {compareResult.sample_id})</span>
                <div className={styles.metaVal}>
                  ΔH = {Number(compareResult.deltas?.uncertainty_delta ?? 0) >= 0 ? "+" : ""}
                  {Number(compareResult.deltas?.uncertainty_delta ?? 0).toFixed(4)} · ΔLatency ={" "}
                  {Number(compareResult.deltas?.latency_delta_ms ?? 0) >= 0 ? "+" : ""}
                  {Number(compareResult.deltas?.latency_delta_ms ?? 0).toFixed(2)} ms
                </div>
                <div className="sf-mono">
                  Decision parity: {compareResult.deltas?.decision_changed ? "SHIFTED" : "MATCHED"}
                </div>
              </div>
            </div>

            <div className={styles.gateChipRow}>
              {domainConfig.sensorOrder.map((sid) => {
                const dg = Number(compareResult.deltas?.gate_deltas?.[sid] ?? 0);
                return (
                  <span key={sid} className={styles.gateChip}>
                    {domainConfig.getSensorShortLabel(sid)}: {dg >= 0 ? "+" : ""}
                    {dg.toFixed(3)}
                  </span>
                );
              })}
            </div>
          </div>
        )}
      </article>

      {/* Model Audit Log */}
      <article className="sf-card">
        <div className={styles.cardHead}>
          <div>
            <h2 className={styles.cardTitle}>Model Switching &amp; Security Audit Trail</h2>
            <p className={styles.cardNote}>Chronological registry swaps, promotions, and authorization checks</p>
          </div>
        </div>

        {auditLoading && auditEvents.length === 0 ? (
          <div className={styles.emptyBox}>Loading model switching &amp; security audit events...</div>
        ) : auditEvents.length === 0 ? (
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
                    <td className="sf-mono">{formatAuditActor(ev.actor)}</td>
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
