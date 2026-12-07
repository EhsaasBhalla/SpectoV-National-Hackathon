import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { AlertTriangle, Download, RefreshCw, Search, ShieldCheck, TrendingUp } from "lucide-react";

import { downloadProjectReportPdf, fetchEvaluation, previewRiskPolicy } from "../../api/evaluation.js";
import { useInfera } from "../../state/InferaContext.jsx";
import styles from "./EvaluationPage.module.css";

function _fmtNum(val, digits = 3) {
  if (val == null || val === "") return "—";
  const n = Number(val);
  return Number.isFinite(n) ? n.toFixed(digits) : String(val);
}

function _fmtPct(val) {
  if (val == null || val === "") return "—";
  const n = Number(val);
  return Number.isFinite(n) ? `${Math.round(n * 100)}%` : String(val);
}

const EVAL_SPLIT_LABELS = {
  "exact6_split==test": "Within-Drive Test Split",
  test: "Held-Out Night-Rain Test Split",
  calib: "Held-Out Calibration Split",
};

const CALIB_METHOD_LABELS = {
  temperature_scaling_plus_logit_bias: "Temperature Scaling + Logit Bias",
  temperature_scaling: "Temperature Scaling",
};

const SUPPORT_GROUP_LABELS = {
  all_core: "Full Core-3 Sensors",
  exact_six: "All 6 Synchronized Sensors",
  one_core_missing: "1 Core Sensor Missing",
  two_core_missing: "2 Core Sensors Missing",
  rgb_only: "RGB Camera Only",
  thermal_only: "Thermal IR Only",
  lidar_only: "LiDAR Only",
};

const STRESS_CHECK_LABELS = {
  all_faults_detected: "All Faults Detected",
  corruption_sweeps_count: "Corruption Sweeps Count",
  exact6_masked_latent_cosine: "Exact-6 Latent Cosine",
  exhaustive_63_masks_count: "Exhaustive 63-Mask Frontier",
  masked_latent_cosine: "Core-3 Latent Cosine",
  recovery_k_hysteresis_pass: "Recovery K=5 Hysteresis Pass",
  zero_false_alarms_pass: "Zero False Alarms Pass",
};

function _humanizeKey(raw, mapObj = null) {
  const s = String(raw || "");
  if (mapObj && mapObj[s]) return mapObj[s];
  return s
    .replace(/==/g, " · ")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function _riskCurvePoints(curve, metricKey, w = 460, h = 180, padX = 38, padTop = 30, padBottom = 34) {
  if (!Array.isArray(curve) || curve.length === 0) return { pts: "", circles: [], yMin: 0, yMax: 1 };
  const iw = w - padX * 2;
  const ih = h - padTop - padBottom;
  const sorted = [...curve].sort((a, b) => Number(a.coverage ?? 0) - Number(b.coverage ?? 0));
  const accValues = sorted.map((pt) =>
    Math.max(0, Math.min(1, Number(pt[metricKey] ?? pt.selective_macro_f1_on_estimate ?? pt.selective_bucket_acc ?? 0))),
  );
  const rawMin = Math.min(...accValues);
  const yMin = rawMin > 0.35 ? Math.max(0, Math.floor(rawMin * 10) / 10 - 0.15) : 0;
  const yMax = 1.0;
  const ySpan = Math.max(0.15, yMax - yMin);

  const rawPoints = sorted.map((pt, i) => {
    const cov = Math.max(0, Math.min(1, Number(pt.coverage ?? 0)));
    const acc = accValues[i];
    return {
      x: padX + cov * iw,
      y: padTop + ((yMax - acc) / ySpan) * ih,
      cov,
      acc,
      thresh: pt.uncertainty_threshold,
    };
  });

  // Merge coincident coordinates (e.g. saturation plateau τ=0.65..1.00 at cov=100%) so labels never overlap
  const merged = [];
  for (const pt of rawPoints) {
    const prev = merged[merged.length - 1];
    if (prev && Math.abs(pt.x - prev.x) < 2 && Math.abs(pt.y - prev.y) < 2) {
      prev.endThresh = pt.thresh;
    } else {
      merged.push({ ...pt, endThresh: pt.thresh });
    }
  }

  const rawCircles = merged.map((pt, idx) => {
    const anchor = pt.x < padX + 65 ? "start" : pt.x > w - padX - 65 ? "end" : "middle";
    const threshTag =
      pt.endThresh != null && String(pt.endThresh) !== String(pt.thresh)
        ? `${pt.thresh}..${pt.endThresh}`
        : `${pt.thresh}`;
    return {
      idx,
      x: pt.x,
      y: pt.y,
      cov: pt.cov,
      acc: pt.acc,
      thresh: threshTag,
      anchor,
      labelY: Math.max(14, pt.y - 10),
      placedBelow: false,
    };
  });

  for (let i = 1; i < rawCircles.length; i += 1) {
    const cur = rawCircles[i];
    const prev = rawCircles[i - 1];
    if (Math.abs(cur.x - prev.x) < 110 && Math.abs(cur.labelY - prev.labelY) < 18) {
      cur.placedBelow = !prev.placedBelow;
      cur.labelY = cur.placedBelow
        ? Math.min(h - padBottom - 4, cur.y + 18)
        : Math.max(14, cur.y - 11);
    }
  }

  return {
    pts: rawCircles.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" "),
    circles: rawCircles,
    yMin,
    yMax,
  };
}

export function EvaluationPage() {
  const { domainConfig, selectedSampleId, selectedRunId, latestInference, latestRecovery } = useInfera();
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [loadError, setLoadError] = useState(null);
  const [sliceFilter, setSliceFilter] = useState("");
  const [policyTau, setPolicyTau] = useState(0.92);
  const [policyPreview, setPolicyPreview] = useState(null);
  const [editedUnitCosts, setEditedUnitCosts] = useState({});

  const unitCosts = (() => {
    const base = {};
    for (const [k, v] of Object.entries(domainConfig.unitAssumptions || {})) {
      base[k] = Number(v?.cost_usd ?? 0);
    }
    const apiMap = data?.subset_frontier?.default_sensor_unit_assumption;
    if (apiMap && typeof apiMap === "object") {
      for (const [k, v] of Object.entries(apiMap)) {
        base[k] = Number(v?.cost_usd ?? 0);
      }
    }
    return { ...base, ...editedUnitCosts };
  })();

  const loadEval = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const res = await fetchEvaluation();
      setData(res);
      if (res?.default_policy_preview) {
        setPolicyPreview(res.default_policy_preview);
        if (res.default_policy_preview.threshold != null) {
          setPolicyTau(Number(res.default_policy_preview.threshold));
        }
      }
    } catch (err) {
      if (err?.name !== "AbortError") {
        setLoadError(err?.message || "Failed loading held-out evaluation bundle.");
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setLoadError(null);
    fetchEvaluation()
      .then((res) => {
        if (!active) return;
        setData(res);
        if (res?.default_policy_preview) {
          setPolicyPreview(res.default_policy_preview);
          if (res.default_policy_preview.threshold != null) {
            setPolicyTau(Number(res.default_policy_preview.threshold));
          }
        }
      })
      .catch((err) => {
        if (active && err?.name !== "AbortError") {
          setLoadError(err?.message || "Failed loading held-out evaluation bundle.");
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const handlePolicyChange = async (nextTau) => {
    const num = Number(nextTau);
    setPolicyTau(num);
    try {
      const preview = await previewRiskPolicy(num);
      setPolicyPreview(preview);
    } catch {
      // Retain last valid policy preview cleanly if request drops
    }
  };

  const metrics = data?.metrics || {};
  const exact6 = data?.exact6_metrics || {};
  const calib = data?.calibration || {};
  const uncal = calib?.uncalibrated_calib || {};
  const postCal = calib?.calibrated_calib || {};
  const groupEntries = Object.entries(calib?.group_metrics || {});
  const riskCurve = Array.isArray(calib?.risk_coverage_curve) ? calib.risk_coverage_curve : [];
  const curveSvg = _riskCurvePoints(riskCurve, "selective_bucket_acc");

  const stress = data?.stress_tests || {};
  const healthEval = stress?.sensor_health_eval || {};
  const stressTests = stress?.validation_stress_tests || {};
  const utility = stress?.counterfactual_utility || {};
  const modalityEntries = Object.entries(utility?.modalities || utility?.per_modality_utility || {});

  const needle = sliceFilter.trim().toLowerCase();
  const drivesRows = (data?.slices?.per_drive_metrics || []).filter(
    (r) => !needle || String(r.drive_id || "").toLowerCase().includes(needle),
  );
  const maskRows = (data?.slices?.per_mask_metrics || []).filter(
    (r) =>
      !needle ||
      String(r.mask_name || "").toLowerCase().includes(needle) ||
      String(r.support_tier || "").toLowerCase().includes(needle) ||
      String(r.mask_bits || "").toLowerCase().includes(needle),
  );

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">Held-Out Test Suite &amp; Temperature Calibration</span>
          <h1 className={styles.title}>Evaluation, Calibration &amp; Slice Benchmarks</h1>
          <p className={styles.subtitle}>
            Inspect Core-3 and within-drive Exact-6 held-out metrics, temperature scaling ECE gains, risk–coverage
            abstention curves, and counterfactual modality utility.
          </p>
        </div>

        <div className={styles.headerActions}>
          <nav className="sf-subnav" aria-label="Evaluation and Data views">
            <Link to="/evaluation" className="sf-subtab-active">
              Benchmarks &amp; Policy
            </Link>
            <Link to="/profiles" className="sf-subtab">
              Dataset Contracts
            </Link>
          </nav>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() => void loadEval()}
            disabled={loading}
          >
            <RefreshCw size={14} aria-hidden="true" />
            <span>{loading ? "Loading..." : "Refresh Report"}</span>
          </button>
          <button
            type="button"
            className="sf-btn-primary"
            onClick={async () => {
              setDownloadingPdf(true);
              try {
                await downloadProjectReportPdf({
                  sampleId: selectedSampleId,
                  runId: latestInference?.run_id || selectedRunId,
                  simId: latestRecovery?.sim_id,
                  policyTau,
                });
              } catch (err) {
                setLoadError(err?.message || "Failed generating operational PDF audit report.");
              } finally {
                setDownloadingPdf(false);
              }
            }}
            disabled={downloadingPdf}
          >
            <Download size={14} aria-hidden="true" />
            <span>{downloadingPdf ? "Building PDF..." : "Download Audit Report (PDF)"}</span>
          </button>
        </div>
      </div>

      {loadError ? (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{loadError}</span>
        </div>
      ) : null}

      {data?.eval_scope_note ? (
        <div className={styles.scopeBanner}>
          <ShieldCheck size={16} className={styles.scopeIcon} aria-hidden="true" />
          <span>{data.eval_scope_note}</span>
        </div>
      ) : null}

      {loading && !data ? (
        <article className="sf-card">Loading held-out evaluation reports and calibration benchmarks...</article>
      ) : !data ? null : (
        <>
          {/* Summary KPI Grid */}
          <section className={styles.kpiGrid} aria-label="Frozen test benchmark summary">
            <article className="sf-card">
              <span className="sf-data-label">Core-3 Macro-F1</span>
              <div className={styles.kpiBig}>{_fmtNum(metrics.macro_f1_supported_classes, 3)}</div>
              <div className={styles.kpiSub}>
                Bucket Acc: {_fmtPct(metrics.mean_bucket_acc)} · n={metrics.n_samples ?? "—"}
              </div>
            </article>

            <article className="sf-card">
              <span className="sf-data-label">Calibrated ECE / NLL</span>
              <div className={styles.kpiBig}>{_fmtNum(metrics.ece, 3)}</div>
              <div className={styles.kpiSub}>
                NLL: {_fmtNum(metrics.nll, 3)} · Brier: {_fmtNum(metrics.brier, 3)}
              </div>
            </article>

            <article className="sf-card">
              <span className="sf-data-label">Selective Abstention</span>
              <div className={styles.kpiBig}>{_fmtPct(metrics.coverage)} cov</div>
              <div className={styles.kpiSub}>
                Abstain: {_fmtPct(metrics.abstain_rate)} · Sel-F1: {_fmtNum(metrics.selective_macro_f1_on_estimate, 3)}
              </div>
            </article>

            <article className="sf-card">
              <span className="sf-data-label">Exact-6 Within-Drive</span>
              <div className={styles.kpiBig}>
                {exact6.macro_f1_supported_classes != null
                  ? _fmtNum(exact6.macro_f1_supported_classes, 3)
                  : exact6.status || "UNAVAILABLE"}
              </div>
              <div className={styles.kpiSub}>
                {exact6.within_drive_warning ||
                  (exact6.eval_split_used ? _humanizeKey(exact6.eval_split_used, EVAL_SPLIT_LABELS) : "Evaluated strictly within-drive")}
              </div>
            </article>
          </section>

          {/* Calibration Comparison & Risk-Coverage Curve */}
          <section className={styles.twoColGrid}>
            <article className="sf-card">
              <div className={styles.cardHead}>
                <div>
                  <h2 className={styles.cardTitle}>Temperature Scaling Calibration</h2>
                  <p className={styles.cardNote}>
                    Calib Split · Method: {_humanizeKey(calib.method || "temperature_scaling", CALIB_METHOD_LABELS)} · T ={" "}
                    {_fmtNum(calib.temperature, 3)} · τ = {_fmtNum(calib.abstain_uncertainty_threshold, 2)} (vs. Test ECE{" "}
                    {_fmtNum(metrics.ece, 3)} above)
                  </p>
                </div>
              </div>

              {calib.status === "UNAVAILABLE" ? (
                <div className={styles.emptyBox}>Calibration report unavailable.</div>
              ) : (
                <div className={styles.calibGrid}>
                  {[
                    { key: "ece", label: "ECE (Lower is better)" },
                    { key: "nll", label: "NLL (Lower is better)" },
                    { key: "brier", label: "Brier Score" },
                  ].map((m) => {
                    const before = Number(uncal[m.key] ?? 0);
                    const after = Number(postCal[m.key] ?? 0);
                    const scale = Math.max(before, after, 0.25);
                    return (
                      <div key={m.key} className={styles.calibRow}>
                        <div className={styles.calibMeta}>
                          <span>{m.label}</span>
                          <span className="sf-mono">
                            {_fmtNum(uncal[m.key], 3)} → <strong className={styles.accentTeal}>{_fmtNum(postCal[m.key], 3)}</strong>
                          </span>
                        </div>
                        <div className={styles.dualBars}>
                          <div className={styles.track}>
                            <div className={styles.uncalFill} style={{ width: `${Math.round((before / scale) * 100)}%` }} />
                          </div>
                          <div className={styles.track}>
                            <div className={styles.calFill} style={{ width: `${Math.round((after / scale) * 100)}%` }} />
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </article>

            <article className="sf-card">
              <div className={styles.cardHead}>
                <div>
                  <h2 className={styles.cardTitle}>Risk–Coverage Selective Abstention Curve</h2>
                  <p className={styles.cardNote}>Coverage (%) vs. Selective Accuracy across uncertainty thresholds</p>
                </div>
                <TrendingUp size={15} className={styles.accentTeal} aria-hidden="true" />
              </div>

              {riskCurve.length === 0 ? (
                <div className={styles.emptyBox}>No risk–coverage threshold points reported.</div>
              ) : (
                <div className={styles.chartWrap}>
                  <svg
                    viewBox="0 0 460 180"
                    className={styles.svgChart}
                    role="img"
                    aria-label="Risk coverage curve comparing coverage against selective accuracy"
                  >
                    <line x1="38" y1="146" x2="426" y2="146" className={styles.axisLine} />
                    <line x1="38" y1="30" x2="38" y2="146" className={styles.axisLine} />
                    <text x="33" y="34" textAnchor="end" className={styles.svgAxisLabel}>
                      100%
                    </text>
                    <text x="33" y="148" textAnchor="end" className={styles.svgAxisLabel}>
                      {Math.round((curveSvg.yMin || 0) * 100)}%
                    </text>
                    {curveSvg.pts ? (
                      <polyline fill="none" stroke="var(--sf-teal)" strokeWidth="2.4" points={curveSvg.pts} />
                    ) : null}
                    {curveSvg.circles.map((c) => (
                      <g key={c.idx}>
                        <circle cx={c.x} cy={c.y} r="4.5" fill="var(--sf-teal)" />
                        <text x={c.x} y={c.labelY} textAnchor={c.anchor} className={styles.svgTag}>
                          τ={c.thresh} ({Math.round(c.acc * 100)}%)
                        </text>
                      </g>
                    ))}
                    <text x="230" y="168" textAnchor="middle" className={styles.svgAxisLabel}>
                      Coverage ({curveSvg.circles.map((c) => `${Math.round(c.cov * 100)}%`).join(" → ")})
                    </text>
                  </svg>
                </div>
              )}
            </article>
          </section>

          {/* Support Group Bars + Counterfactual Utility */}
          <section className={styles.twoColGrid}>
            <article className="sf-card">
              <div className={styles.cardHead}>
                <div>
                  <h2 className={styles.cardTitle}>Availability Support Group Comparison</h2>
                  <p className={styles.cardNote}>Performance grouped by surviving sensor support tiers</p>
                </div>
              </div>

              {groupEntries.length === 0 ? (
                <div className={styles.emptyBox}>No group metrics reported.</div>
              ) : (
                <div className={styles.groupList}>
                  {groupEntries.map(([gname, g]) => {
                    const f1 = g?.macro_f1_supported;
                    const pct = f1 != null ? Math.round(Math.max(0, Math.min(1, Number(f1))) * 100) : 0;
                    return (
                      <div key={gname} className={styles.groupItem}>
                        <div className={styles.groupHead}>
                          <strong>{_humanizeKey(gname, SUPPORT_GROUP_LABELS)}</strong>
                          <span className="sf-mono">
                            {f1 != null ? `F1 ${_fmtNum(f1, 3)} · ECE ${_fmtNum(g.ece, 3)}` : g?.status || "SKIPPED"} (n=
                            {g?.n_samples ?? 0})
                          </span>
                        </div>
                        <div className={styles.track}>
                          <div className={styles.groupFill} style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </article>

            <article className="sf-card">
              <div className={styles.cardHead}>
                <div>
                  <h2 className={styles.cardTitle}>Counterfactual Modality Utility (Δ)</h2>
                  <p className={styles.cardNote}>Measured marginal value when masking individual sensors</p>
                </div>
              </div>

              {modalityEntries.length > 0 ? (
                <div className={styles.groupList}>
                  {modalityEntries.map(([sid, m]) => {
                    const drop =
                      m?.val_macro_f1_with != null && m?.val_macro_f1_without != null
                        ? Number(m.val_macro_f1_with) - Number(m.val_macro_f1_without)
                        : null;
                    return (
                      <div key={sid} className={styles.groupItem}>
                        <div className={styles.groupHead}>
                          <span className={styles.modTitle} style={{ color: domainConfig.getSensorColor(sid) }}>
                            {domainConfig.getSensorShortLabel(sid)}
                          </span>
                          <span className="sf-mono">
                            {m?.status === "EVALUATED"
                              ? `ΔNLL ${_fmtNum(m.mean_delta_nll, 4)} · ΔF1 ${_fmtNum(drop, 3)} (n=${m.n_eligible_eval_samples})`
                              : m?.status || "SKIPPED"}
                          </span>
                        </div>
                        <div className={styles.track}>
                          <div
                            className={styles.groupFill}
                            style={{
                              width: `${Math.round(Math.max(0, Math.min(1, Number(m?.helpful_fraction ?? 0))) * 100)}%`,
                              background: domainConfig.getSensorColor(sid),
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className={styles.scalarUtility}>
                  <div>
                    <span className="sf-data-label">Fusion vs. RGB-Only F1 Gain</span>
                    <div className={styles.kpiBig}>+{_fmtNum(utility.fusion_vs_rgb_only_f1_gain, 3)}</div>
                  </div>
                  <div>
                    <span className="sf-data-label">Fusion vs. LiDAR-Only F1 Gain</span>
                    <div className={styles.kpiBig}>+{_fmtNum(utility.fusion_vs_lidar_only_f1_gain, 3)}</div>
                  </div>
                  <div>
                    <span className="sf-data-label">Missing-LiDAR Macro-F1</span>
                    <div className={styles.kpiBig}>{_fmtNum(utility.missing_lidar_macro_f1, 3)}</div>
                  </div>
                </div>
              )}
            </article>
          </section>

          {/* Sensor Health Detection Benchmark & Stress Tests */}
          <section className={styles.twoColGrid}>
            <article className="sf-card">
              <h2 className={styles.cardTitle}>Sensor Health Detection Benchmark</h2>
              <div className={styles.kvGrid}>
                {healthEval.precision != null ? (
                  <>
                    <div>
                      <span className="sf-data-label">Precision</span>
                      <div className={styles.kvVal}>{_fmtPct(healthEval.precision)}</div>
                    </div>
                    <div>
                      <span className="sf-data-label">Recall</span>
                      <div className={styles.kvVal}>{_fmtPct(healthEval.recall)}</div>
                    </div>
                    <div>
                      <span className="sf-data-label">False Alarm Rate</span>
                      <div className={styles.kvVal}>{_fmtPct(healthEval.false_alarm_rate)}</div>
                    </div>
                    <div>
                      <span className="sf-data-label">Recovery Steps (K)</span>
                      <div className={styles.kvVal}>
                        {(() => {
                          const recSteps = healthEval.measured_time_to_recover_steps;
                          if (recSteps && typeof recSteps === "object") {
                            const vals = Object.values(recSteps)
                              .map((x) => Number(x))
                              .filter(Number.isFinite);
                            const unique = [...new Set(vals)];
                            const stepLabel =
                              unique.length === 1
                                ? `${unique[0]} steps`
                                : vals.length > 0
                                  ? `${Math.min(...vals)}–${Math.max(...vals)} steps`
                                  : "—";
                            return healthEval.configured_recovery_valid_samples_K != null
                              ? `${stepLabel} (K=${healthEval.configured_recovery_valid_samples_K})`
                              : stepLabel;
                          }
                          return recSteps ?? healthEval.configured_recovery_valid_samples_K ?? "—";
                        })()}
                      </div>
                    </div>
                  </>
                ) : (
                  <>
                    <div>
                      <span className="sf-data-label">Missing Detected</span>
                      <div className={styles.kvVal}>{_fmtPct(healthEval.missing_detected_rate)}</div>
                    </div>
                    <div>
                      <span className="sf-data-label">Degraded Detected</span>
                      <div className={styles.kvVal}>{_fmtPct(healthEval.degraded_detected_rate)}</div>
                    </div>
                    <div>
                      <span className="sf-data-label">Recovery K</span>
                      <div className={styles.kvVal}>{healthEval.recovery_k_required ?? "—"}</div>
                    </div>
                    <div>
                      <span className="sf-data-label">Degrade Window N</span>
                      <div className={styles.kvVal}>{healthEval.degraded_enter_windows_n ?? "—"}</div>
                    </div>
                  </>
                )}
              </div>
            </article>

            <article className="sf-card">
              <h2 className={styles.cardTitle}>Validation Stress Checks</h2>
              <p className={styles.cardNote}>
                Automated safety invariants executed across isolated held-out corruption &amp; zero-evidence slices
              </p>
              {Object.keys(stressTests).length === 0 ? (
                <div className={styles.emptyBox}>No automated stress-check metrics reported.</div>
              ) : (
                <div className={styles.stressGrid}>
                  {Object.entries(stressTests).map(([k, v]) => {
                    const displayVal =
                      typeof v === "boolean"
                        ? v
                          ? "PASS"
                          : "FAIL"
                        : typeof v === "number"
                          ? Number.isInteger(v) && k.includes("count")
                            ? String(v)
                            : v <= 1 && v >= 0 && k.includes("rate")
                              ? _fmtPct(v)
                              : _fmtNum(v, 3)
                          : String(v);
                    const tone = v === false ? "abstained" : "healthy";
                    return (
                      <div key={k} className={styles.stressItem}>
                        <span className="sf-data-label">{_humanizeKey(k, STRESS_CHECK_LABELS)}</span>
                        <span className="sf-badge" data-tone={tone}>
                          {displayVal}
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}
            </article>
          </section>

          {/* Operational Abstention Policy Tuner & Subset Cost-Safety Frontier */}
          <section className={styles.twoColGrid} aria-label="Operational abstention policy and modality frontier">
            <article className="sf-card">
              <div className={styles.cardHead}>
                <div>
                  <h2 className={styles.cardTitle}>Abstention Policy Operating Point (τ)</h2>
                  <p className={styles.cardNote}>
                    Explore held-out safety vs. automation coverage trade-off without retraining
                  </p>
                </div>
              </div>

              <div className={styles.policyBox}>
                <div className={styles.policySliderRow}>
                  <label className="sf-data-label" htmlFor="eval-policy-tau">
                    Threshold τ_abstain = {policyTau.toFixed(2)}
                  </label>
                  <input
                    id="eval-policy-tau"
                    type="range"
                    min="0.50"
                    max="0.95"
                    step="0.01"
                    value={policyTau}
                    onChange={(e) => void handlePolicyChange(e.target.value)}
                  />
                </div>

                {policyPreview ? (
                  <>
                    <div className={styles.scalarUtility}>
                      <div>
                        <span className="sf-data-label">Est. Coverage</span>
                        <div className={styles.kpiBig}>{_fmtPct(policyPreview.coverage)}</div>
                      </div>
                      <div>
                        <span className="sf-data-label">Est. Abstain</span>
                        <div className={styles.kpiBig}>{_fmtPct(policyPreview.abstain_rate)}</div>
                      </div>
                      <div>
                        <span className="sf-data-label">Selective Acc</span>
                        <div className={styles.kpiBig}>{_fmtPct(policyPreview.selective_bucket_acc)}</div>
                      </div>
                    </div>
                    <p className={styles.cardNote}>
                      Profile: <strong>{policyPreview.risk_profile_label || "Balanced"}</strong> ·{" "}
                      {policyPreview.note}
                    </p>
                  </>
                ) : null}
              </div>
            </article>

            <article className="sf-card">
              <div className={styles.cardHead}>
                <div>
                  <h2 className={styles.cardTitle}>Modality Subset Frontier &amp; Scenario BOM</h2>
                  <p className={styles.cardNote}>
                    Editable hardware unit cost assumption ($) paired strictly with measured per-mask F1
                  </p>
                </div>
              </div>

              {(() => {
                const subRows = data?.subset_frontier?.subsets || [];
                const orderSensors = data?.subset_frontier?.sensor_order || domainConfig.sensorOrder;
                const bomSensors = orderSensors.slice(0, 4);
                const bitCost = (bits) => {
                  const clean = String(bits || "");
                  if (!clean) return null;
                  let total = 0;
                  for (let i = 0; i < Math.min(clean.length, orderSensors.length); i += 1) {
                    if (clean[i] === "1") total += Number(unitCosts[orderSensors[i]] ?? 0);
                  }
                  return total;
                };
                const formatBomCell = (sr) => {
                  const masks =
                    Array.isArray(sr.candidate_masks) && sr.candidate_masks.length > 0
                      ? sr.candidate_masks
                      : sr.mask_bits
                        ? [sr.mask_bits]
                        : [];
                  const totals = masks.map(bitCost).filter((v) => v != null);
                  if (totals.length === 0) return "—";
                  const lo = Math.min(...totals);
                  const hi = Math.max(...totals);
                  if (lo === hi) return `$${lo.toLocaleString()}`;
                  return `$${lo.toLocaleString()}–$${hi.toLocaleString()}`;
                };
                return (
                  <>
                    <div className={styles.bomInputs}>
                      {bomSensors.map((sid) => {
                        const lbl = domainConfig.getSensorShortLabel(sid);
                        return (
                          <label key={`bom-${sid}`} className={styles.bomField}>
                            <span className="sf-mono">{lbl} ($)</span>
                            <input
                              type="number"
                              min="0"
                              max="50000"
                              step="10"
                              className="sf-input"
                              aria-label={`${lbl} scenario cost`}
                              value={unitCosts[sid] ?? 0}
                              onChange={(e) =>
                                setEditedUnitCosts((prev) => ({
                                  ...prev,
                                  [sid]: Math.max(0, Number(e.target.value || 0)),
                                }))
                              }
                            />
                          </label>
                        );
                      })}
                    </div>

                    {subRows.length === 0 ? (
                  <div className={styles.emptyBox}>No held-out subset mask slices reported.</div>
                ) : (
                  <div className="sf-table-wrap">
                    <table className="sf-table">
                      <thead>
                        <tr>
                          <th>Subset Mask</th>
                          <th>Est. BOM ($)</th>
                          <th>Macro-F1</th>
                          <th>Abstain</th>
                        </tr>
                      </thead>
                      <tbody>
                        {subRows.slice(0, 8).map((sr) => (
                          <tr key={`fr-${sr.mask_name}`}>
                            <td className="sf-mono">{sr.mask_name}</td>
                            <td className="sf-mono">{formatBomCell(sr)}</td>
                            <td className="sf-mono">{_fmtNum(sr.macro_f1, 3)}</td>
                            <td className="sf-mono">{_fmtPct(sr.abstain_rate)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
                  </>
                );
              })()}
            </article>
          </section>

          {/* Searchable Per-Drive & Per-Mask Slice Tables */}
          <article className="sf-card">
            <div className={styles.tableToolbar}>
              <div>
                <h2 className={styles.cardTitle}>Per-Drive &amp; Per-Mask Evaluation Slices</h2>
                <p className={styles.cardNote}>Held-out benchmark performance by driving sequence and surviving sensor mask</p>
              </div>
              <div className={styles.searchBox}>
                <Search size={14} aria-hidden="true" />
                <input
                  type="search"
                  className={styles.searchInput}
                  placeholder="Filter drives or masks..."
                  aria-label="Filter evaluation slices"
                  value={sliceFilter}
                  onChange={(e) => setSliceFilter(e.target.value)}
                />
              </div>
            </div>

            <div className={styles.sliceTables}>
              <div>
                <h3 className={styles.subTitle}>Per-Drive Breakdown ({drivesRows.length})</h3>
                <div className="sf-table-wrap">
                  <table className="sf-table">
                    <thead>
                      <tr>
                        <th>Drive ID</th>
                        <th>Samples</th>
                        <th>Macro-F1</th>
                        <th>Bucket Acc</th>
                        <th>ECE</th>
                      </tr>
                    </thead>
                    <tbody>
                      {drivesRows.length === 0 ? (
                        <tr>
                          <td colSpan={5} className="sf-mono">
                            No drives match filter &quot;{sliceFilter}&quot;.
                          </td>
                        </tr>
                      ) : (
                        drivesRows.map((r) => (
                          <tr key={r.drive_id}>
                            <td className="sf-mono">{r.drive_id}</td>
                            <td className="sf-mono">{r.n_samples}</td>
                            <td className="sf-mono">{_fmtNum(r.macro_f1_supported ?? r.macro_f1, 3)}</td>
                            <td className="sf-mono">{_fmtPct(r.mean_bucket_acc)}</td>
                            <td className="sf-mono">{_fmtNum(r.ece, 3)}</td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </div>

              <div>
                <h3 className={styles.subTitle}>Per-Mask Breakdown ({maskRows.length})</h3>
                <div className="sf-table-wrap">
                  <table className="sf-table">
                    <thead>
                      <tr>
                        <th>Mask</th>
                        <th>Tier / Bits</th>
                        <th>Samples</th>
                        <th>Macro-F1</th>
                        <th>Abstain</th>
                      </tr>
                    </thead>
                    <tbody>
                      {maskRows.length === 0 ? (
                        <tr>
                          <td colSpan={5} className="sf-mono">
                            No masks match filter &quot;{sliceFilter}&quot;.
                          </td>
                        </tr>
                      ) : (
                        maskRows.map((r) => (
                          <tr key={r.mask_name}>
                            <td className="sf-mono">{r.mask_name}</td>
                            <td className="sf-mono">{r.support_tier || r.mask_bits || "—"}</td>
                            <td className="sf-mono">{r.n_samples}</td>
                            <td className="sf-mono">{_fmtNum(r.macro_f1_supported ?? r.macro_f1, 3)}</td>
                            <td className="sf-mono">{_fmtPct(r.abstain_rate)}</td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </article>
        </>
      )}
    </div>
  );
}
