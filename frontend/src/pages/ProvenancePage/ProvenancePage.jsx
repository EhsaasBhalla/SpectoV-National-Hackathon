import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, ArrowUpRight, Download, FileSearch, RefreshCw, X } from "lucide-react";

import { fetchRunProvenance } from "../../api/inference.js";
import { EvidenceBadge, evidenceKind } from "../../components/EvidenceBadge/EvidenceBadge.jsx";
import { ExplainAssistantPanel } from "../../components/ExplainAssistantPanel/ExplainAssistantPanel.jsx";
import { GateAllocationPanel } from "../../components/GateAllocationPanel/GateAllocationPanel.jsx";
import { ProvenanceTable } from "../../components/ProvenanceTable/ProvenanceTable.jsx";
import { ReconstructionEvidencePanel } from "../../components/ReconstructionEvidencePanel/ReconstructionEvidencePanel.jsx";
import { useInfera } from "../../state/InferaContext.jsx";
import styles from "./ProvenancePage.module.css";

function _relationshipKind(statusValue) {
  const k = evidenceKind(statusValue);
  if (k === "revalidated") return "revalidated";
  if (k === "observed") return "observed";
  if (k === "inferred") return "inferred";
  if (k === "stale" || k === "uncertain") return "uncertain";
  return "abstained";
}

export function ProvenancePage() {
  const {
    domainConfig,
    runs,
    selectedRunId,
    setSelectedRunId,
    latestInference,
    latestProvenance,
    error,
    refreshConnection,
  } = useInfera();
  const sensorIds = domainConfig.sensorOrder;
  const countBuckets = domainConfig.countBuckets;

  const [provenanceData, setProvenanceData] = useState(null);
  const [selectedField, setSelectedField] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState(null);

  const runOptionsMap = new Map();
  if (latestInference?.run_id) {
    runOptionsMap.set(latestInference.run_id, latestInference);
  }
  for (const r of runs) {
    if (r?.run_id && !runOptionsMap.has(r.run_id)) {
      runOptionsMap.set(r.run_id, r);
    }
  }
  const runOptions = Array.from(runOptionsMap.values());
  const activeRunId = selectedRunId || runOptions[0]?.run_id || "";

  useEffect(() => {
    if (!activeRunId) {
      setProvenanceData(null);
      setSelectedField(null);
      return undefined;
    }

    if (latestProvenance?.run_id === activeRunId) {
      setProvenanceData(latestProvenance);
      setLoadError(null);
      return undefined;
    }

    let active = true;
    setLoading(true);
    setLoadError(null);

    fetchRunProvenance(activeRunId)
      .then((res) => {
        if (!active) return;
        setProvenanceData(res);
        setSelectedField(null);
      })
      .catch((err) => {
        if (!active || err?.name === "AbortError") return;
        setLoadError(err?.message || `Failed to load provenance for run '${activeRunId}'.`);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [activeRunId, latestProvenance]);

  const fields = Array.isArray(provenanceData?.fields) ? provenanceData.fields : [];
  const sensorStatus = provenanceData?.sensor_status || {};

  const reloadActiveProvenance = async () => {
    setLoading(true);
    setLoadError(null);
    try {
      await refreshConnection();
      if (activeRunId) {
        const fresh = await fetchRunProvenance(activeRunId);
        setProvenanceData(fresh);
      }
    } catch (err) {
      setLoadError(err?.message || "Failed refreshing provenance ledger.");
    } finally {
      setLoading(false);
    }
  };

  const handleExportAuditPacket = () => {
    if (!provenanceData) return;
    const packet = {
      schema: "infera-audit-packet-v1",
      exported_at_utc: new Date().toISOString(),
      run_id: provenanceData.run_id,
      sample_id: provenanceData.sample_id,
      drive_id: provenanceData.drive_id,
      model_ref: provenanceData.model_ref,
      calibration_ref: provenanceData.calibration_ref,
      decision: provenanceData.decision,
      abstain_reason: provenanceData.abstain_reason,
      support_tier: provenanceData.support_tier,
      uncertainty_score: provenanceData.uncertainty_score,
      sensor_status: provenanceData.sensor_status,
      fields: provenanceData.fields,
    };
    const blob = new Blob([JSON.stringify(packet, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `infera_audit_${provenanceData.run_id || "run"}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">Epistemic Ledger &amp; Boundary Audit</span>
          <h1 className={styles.title}>Evidence &amp; Provenance Explorer</h1>
          <p className={styles.subtitle}>
            Inspect strict OBSERVED telemetry boundaries versus INFERRED class predictions and ABSTAINED halts across
            persisted runs.
          </p>
        </div>

        <div className={styles.headerActions}>
          <Link to="/failure-lab" className="sf-btn-ghost">
            <span>Open Failure Lab</span>
            <ArrowUpRight size={14} aria-hidden="true" />
          </Link>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={handleExportAuditPacket}
            disabled={!provenanceData}
          >
            <Download size={14} aria-hidden="true" />
            <span>Export Audit Packet</span>
          </button>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() => void reloadActiveProvenance()}
            disabled={loading}
          >
            <RefreshCw size={14} aria-hidden="true" />
            <span>{loading ? "Loading..." : "Refresh Ledger"}</span>
          </button>
        </div>
      </div>

      {(error || loadError) && (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{error || loadError}</span>
        </div>
      )}

      {/* Run Selector & Run Metadata */}
      <section className={styles.runBar} aria-label="Selected inference run for provenance audit">
        <div className={styles.selectCol}>
          <label className="sf-data-label" htmlFor="provenance-run-select">
            Persisted Inference Run
          </label>
          <select
            id="provenance-run-select"
            className="sf-select"
            value={activeRunId}
            onChange={(e) => {
              setSelectedRunId(e.target.value);
              setSelectedField(null);
            }}
          >
            {runOptions.length === 0 && <option value="">No persisted runs available</option>}
            {runOptions.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.run_id} · {r.sample_id} ({r.decision})
              </option>
            ))}
          </select>
        </div>

        {provenanceData ? (
          <div className={styles.runMetaGrid}>
            <div>
              <span className="sf-data-label">Decision</span>
              <div className={styles.metaVal}>
                <span className="sf-badge" data-tone={String(provenanceData.decision || "").toLowerCase()}>
                  {provenanceData.decision}
                </span>
              </div>
            </div>
            <div>
              <span className="sf-data-label">Support Tier</span>
              <div className={styles.metaVal}>{provenanceData.support_tier || "—"}</div>
            </div>
            <div>
              <span className="sf-data-label">Model Ref</span>
              <div className={styles.metaVal}>{provenanceData.model_ref || "—"}</div>
            </div>
            {provenanceData.uncertainty_score != null ? (
              <div>
                <span className="sf-data-label">Scene Entropy</span>
                <div className={styles.metaVal}>H = {Number(provenanceData.uncertainty_score).toFixed(4)}</div>
              </div>
            ) : null}
          </div>
        ) : null}
      </section>

      {provenanceData?.abstain_reason ? (
        <div className={styles.errorBanner} role="status">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>
            <strong>Abstention Reason:</strong> {provenanceData.abstain_reason}
          </span>
        </div>
      ) : null}

      {!activeRunId ? (
        <article className={`sf-card ${styles.emptyState}`}>
          <FileSearch size={24} className={styles.emptyIcon} aria-hidden="true" />
          <h2>No inference run selected</h2>
          <p>
            Run calibrated inference in Overview or inject a counterfactual scenario in Failure Lab to create a
            traceable provenance record.
          </p>
          <Link to="/failure-lab" className="sf-btn-primary">
            Launch Failure Lab
          </Link>
        </article>
      ) : (
        <>
          {provenanceData ? (
            <div className={styles.verdictBanner} role="region" aria-label="Run Audit Summary">
              {(() => {
                const sit = provenanceData.situation_summary;
                if (sit?.environmental_situation) {
                  return (
                    <p>
                      <strong>Audit Summary ({sit.overall_information_state}):</strong>{" "}
                      {sit.environmental_situation}{" "}
                      {sit.lost_information && !sit.lost_information.startsWith("No ") ? sit.lost_information : ""}
                    </p>
                  );
                }
                const obs = sensorIds
                  .filter((id) => String(sensorStatus[id]?.telemetry_status || "").toUpperCase() === "OBSERVED")
                  .map((id) => domainConfig.getSensorShortLabel(id));
                const unavail = sensorIds
                  .filter((id) => String(sensorStatus[id]?.telemetry_status || "").toUpperCase() !== "OBSERVED")
                  .map((id) => domainConfig.getSensorShortLabel(id));
                const isAbstain = provenanceData.decision === "ABSTAIN";
                return (
                  <p>
                    <strong>Audit Summary:</strong>{" "}
                    {obs.length > 0
                      ? `Physical telemetry from ${obs.join(", ")} was directly OBSERVED.`
                      : "Zero physical streams passed pre-normalization health gates."}{" "}
                    {unavail.length > 0 ? `${unavail.join(", ")} were isolated as UNAVAILABLE/STALE.` : ""}{" "}
                    {isAbstain
                      ? "Because eligible support fell below safety boundaries, scene counts remained ABSTAINED / UNCERTAIN."
                      : `Scene count estimates remain INFERRED at calibrated entropy H = ${Number(provenanceData.uncertainty_score ?? 0).toFixed(4)}.`}
                  </p>
                );
              })()}
            </div>
          ) : null}

          {provenanceData ? (
            <ExplainAssistantPanel inference={provenanceData} sensorStatusMap={sensorStatus} />
          ) : null}

          <ReconstructionEvidencePanel inference={provenanceData} />

          {/* Output Field Provenance Table */}
          <article className="sf-card">
            <div className={styles.cardHead}>
              <div>
                <h2 className={styles.cardTitle}>Evidence Ledger ({fields.length} Class Fields)</h2>
                <p className={styles.cardNote}>
                  Click any class row to inspect its calibrated 0 / 1 / 2+ bucket distribution and contributing gate
                  weights
                </p>
              </div>
            </div>

            <ProvenanceTable
              fields={fields}
              selectedFieldName={selectedField?.field}
              onSelectField={(row) => setSelectedField(row)}
            />

            {selectedField ? (
              <div className={styles.detailCard} aria-live="polite">
                <div className={styles.detailHead}>
                  <div>
                    <span className="sf-data-label">Selected Class Evidence Record</span>
                    <h3 className={styles.detailTitle}>
                      {selectedField.field} — Bucket {selectedField.value}
                    </h3>
                  </div>
                  <button
                    type="button"
                    className="sf-btn-ghost"
                    onClick={() => setSelectedField(null)}
                    aria-label="Close selected evidence record"
                  >
                    <X size={14} aria-hidden="true" />
                    <span>Close</span>
                  </button>
                </div>

                <div className={styles.bucketDist}>
                  {countBuckets.map((b) => {
                    const prob = Number(selectedField.bucket_probs?.[b] ?? 0);
                    const pct = Math.round(Math.max(0, Math.min(1, prob)) * 100);
                    return (
                      <div key={b} className={styles.bucketBox}>
                        <span className={styles.bucketLabel}>Count {b}</span>
                        <strong className={styles.bucketNum}>{pct}%</strong>
                        <div className={styles.bucketTrack}>
                          <div className={styles.bucketFill} style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : null}
          </article>

          {/* Relationship Graph & Gate Alpha Breakdown */}
          <section className={styles.twoColGrid}>
            <article className="sf-card">
              <div className={styles.cardHead}>
                <div>
                  <h2 className={styles.cardTitle}>Epistemic Relationship Links</h2>
                  <p className={styles.cardNote}>SOLID = OBSERVED · DASHED = INFERRED · BROKEN = ABSTAINED / UNAVAILABLE</p>
                </div>
              </div>

              <div className={styles.legendRow}>
                <span className={styles.legendItem}>
                  <span className={styles.connectorSample} data-kind="observed" />
                  Observed
                </span>
                <span className={styles.legendItem}>
                  <span className={styles.connectorSample} data-kind="inferred" />
                  Inferred
                </span>
                <span className={styles.legendItem}>
                  <span className={styles.connectorSample} data-kind="uncertain" />
                  Uncertain / Stale
                </span>
                <span className={styles.legendItem}>
                  <span className={styles.connectorSample} data-kind="revalidated" />
                  Revalidated
                </span>
                <span className={styles.legendItem}>
                  <span className={styles.connectorSample} data-kind="abstained" />
                  Abstained / Unavailable
                </span>
              </div>

              <div className={styles.relList}>
                {sensorIds.map((sid) => {
                  const st = sensorStatus[sid] || {};
                  const infoSt = st.information_state || st.telemetry_status || "UNAVAILABLE";
                  const relKind = _relationshipKind(infoSt);
                  return (
                    <div key={`sensor-${sid}`} className={styles.relRow}>
                      <span className={styles.relLeft} style={{ color: domainConfig.getSensorColor(sid) }}>
                        {domainConfig.getSensorLabel(sid)}
                      </span>
                      <span className={styles.connector} data-kind={relKind} aria-hidden="true" />
                      <div className={styles.relRight}>
                        <EvidenceBadge value={infoSt} />
                        <span className="sf-mono">
                          {st.delta_ms != null ? `${Number(st.delta_ms).toFixed(1)} ms` : "no ts"}
                          {st.branch_disagreement != null ? ` · JSD ${Number(st.branch_disagreement).toFixed(2)}` : ""}
                        </span>
                      </div>
                    </div>
                  );
                })}

                {fields.map((f) => {
                  const infoSt = f.information_state || f.status;
                  const relKind = _relationshipKind(infoSt);
                  const srcs = Array.isArray(f.sources) ? f.sources : [];
                  return (
                    <div key={`field-${f.field}`} className={styles.relRow}>
                      <span className={styles.relLeft}>{f.field}</span>
                      <span className={styles.connector} data-kind={relKind} aria-hidden="true" />
                      <div className={styles.relRight}>
                        <EvidenceBadge value={infoSt} />
                        <span className="sf-mono">
                          {srcs.length > 0
                            ? srcs.map((s) => domainConfig.getSensorShortLabel(s)).join(", ")
                            : "no source"}
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </article>

            <article className="sf-card">
              <div className={styles.cardHead}>
                <div>
                  <h2 className={styles.cardTitle}>Sensor Gate Allocation &amp; Boundaries</h2>
                  <p className={styles.cardNote}>Learned fusion weights αₘ and physical telemetry status</p>
                </div>
              </div>
              <GateAllocationPanel sensorStatus={sensorStatus} />
            </article>
          </section>
        </>
      )}
    </div>
  );
}
