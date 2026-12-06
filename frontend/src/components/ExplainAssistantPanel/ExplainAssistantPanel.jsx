import { useEffect, useState } from "react";
import { AlertCircle, BookOpen, CheckCircle2, ShieldAlert, Sparkles, X } from "lucide-react";

import { explainIncidentAi } from "../../api/inference.js";
import { useDomainConfig } from "../../state/InferaContext.jsx";
import styles from "./ExplainAssistantPanel.module.css";

function _extractUnsyncedSensors(inference, sensorStatusMap, domain) {
  const statusMap = inference?.sensor_status || sensorStatusMap || {};
  return domain.sensorOrder
    .filter((sid) => String(statusMap?.[sid]?.state || "").toUpperCase() === "UNSYNCED")
    .map((sid) => ({
      sid,
      label: domain.getSensorShortLabel(sid) || domain.getSensorLabel(sid),
      syncGrade: String(statusMap?.[sid]?.sync_grade || "APPROXIMATE"),
    }));
}

export function ExplainAssistantPanel({ inference, sensorStatusMap }) {
  const domain = useDomainConfig();
  const [showUnsyncedGuide, setShowUnsyncedGuide] = useState(false);
  const [showTermGuide, setShowTermGuide] = useState(false);
  const [aiResult, setAiResult] = useState(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState(null);

  const runFingerprint = `${inference?.run_id || ""}|${inference?.sample_id || ""}|${inference?.decision || ""}|${inference?.uncertainty_score ?? ""}`;

  useEffect(() => {
    setAiResult(null);
    setAiError(null);
  }, [runFingerprint]);

  const unsynced = _extractUnsyncedSensors(inference, sensorStatusMap, domain);
  const hasTelemetry = Boolean(inference && (inference.decision || inference.sensor_status));
  const certaintyPct =
    inference?.uncertainty_score != null
      ? Math.round(Math.max(0, Math.min(1, 1 - Number(inference.uncertainty_score))) * 100)
      : null;

  const handleGenerateAiExplanation = async () => {
    if (!hasTelemetry || aiLoading) return;
    setAiLoading(true);
    setAiError(null);
    try {
      const res = await explainIncidentAi({
        runId: inference?.run_id || null,
        inference,
        preferLlm: true,
      });
      setAiResult(res);
    } catch (err) {
      setAiError(err?.message || "Unable to generate AI incident briefing.");
    } finally {
      setAiLoading(false);
    }
  };

  return (
    <div className={styles.wrap}>
      {/* Interactive Action & Telemetry Reference Bar (drawers collapsed by default) */}
      <div className={styles.actionBar} role="region" aria-label="Incident briefing and telemetry glossary">
        {hasTelemetry ? (
          <button
            type="button"
            className={styles.aiTriggerBtn}
            onClick={() => (aiResult ? setAiResult(null) : void handleGenerateAiExplanation())}
            disabled={aiLoading}
            aria-expanded={Boolean(aiResult)}
          >
            <Sparkles size={14} aria-hidden="true" />
            <span>
              {aiLoading
                ? "Generating AI Explanation..."
                : aiResult
                  ? "Hide AI Explanation"
                  : "Generate AI Explanation"}
            </span>
          </button>
        ) : null}

        {unsynced.length > 0 ? (
          <button
            type="button"
            className={styles.unsyncedBtn}
            data-open={showUnsyncedGuide ? "true" : "false"}
            aria-expanded={showUnsyncedGuide}
            onClick={() => setShowUnsyncedGuide((prev) => !prev)}
          >
            <AlertCircle size={14} aria-hidden="true" />
            <span>
              Why {unsynced.length} Sensor{unsynced.length > 1 ? "s Are" : " Is"} UNSYNCED?
            </span>
          </button>
        ) : null}

        <button
          type="button"
          className={styles.guideBtn}
          data-open={showTermGuide ? "true" : "false"}
          aria-expanded={showTermGuide}
          onClick={() => setShowTermGuide((prev) => !prev)}
        >
          <BookOpen size={14} aria-hidden="true" />
          <span>{showTermGuide ? "Hide Telemetry Glossary" : "Telemetry Glossary"}</span>
        </button>
      </div>

      {aiError ? (
        <div className={styles.errorBox} role="alert">
          <ShieldAlert size={14} aria-hidden="true" />
          <span>{aiError}</span>
        </div>
      ) : null}

      {/* Expandable 1: UNSYNCED Dataset Alignment Explanation */}
      {showUnsyncedGuide && unsynced.length > 0 ? (
        <section className={styles.noticeDrawer} aria-label="Dataset timestamp synchronization explanation">
          <div className={styles.drawerHead}>
            <div className={styles.drawerTitle}>
              <AlertCircle size={15} className={styles.brassIcon} aria-hidden="true" />
              <strong>
                Why {unsynced.map((u) => u.label).join(", ")} Show UNSYNCED (Capture Synchronization Policy)
              </strong>
            </div>
            <button
              type="button"
              className={styles.closeBtn}
              aria-label="Close UNSYNCED notice"
              onClick={() => setShowUnsyncedGuide(false)}
            >
              <X size={14} aria-hidden="true" />
            </button>
          </div>
          <p className={styles.drawerBody}>
            This captured driving clip (<strong>Core-3 Night-Rain</strong>) only hardware-synchronized the primary{" "}
            <strong>RGB Camera, Thermal IR, and LiDAR 3D</strong> streams inside the strict sub-50 ms alignment budget.{" "}
            {unsynced.map((u) => u.label).join(", ")} recorded coarse/unsynchronized timestamps in the original capture{" "}
            (<code>APPROXIMATE</code>), so INFERA intentionally isolates them as <strong>UNSYNCED</strong> instead of{" "}
            blending mismatched telemetry into object predictions.
          </p>
        </section>
      ) : null}

      {/* Expandable 2: Operator Telemetry Glossary */}
      {showTermGuide ? (
        <section className={styles.guideDrawer} aria-label="Operator telemetry glossary">
          <div className={styles.drawerHead}>
            <div className={styles.drawerTitle}>
              <BookOpen size={15} className={styles.tealIcon} aria-hidden="true" />
              <strong>Operator Telemetry Glossary</strong>
            </div>
            <button
              type="button"
              className={styles.closeBtn}
              aria-label="Close Telemetry Glossary"
              onClick={() => setShowTermGuide(false)}
            >
              <X size={14} aria-hidden="true" />
            </button>
          </div>
          <div className={styles.termGrid}>
            <div className={styles.termCard}>
              <strong>Certainty % vs. Entropy (H)</strong>
              <p>
                {certaintyPct != null
                  ? `Current Certainty is ${certaintyPct}% (Entropy H = ${Number(inference.uncertainty_score).toFixed(3)}). `
                  : ""}
                Entropy near 0.0 means high confidence; above 0.75 (or blackout 1.000) forces a safe <strong>ABSTAIN</strong> halt.
              </p>
            </div>
            <div className={styles.termCard}>
              <strong>Gate Weight (α) / Trust Share</strong>
              <p>
                Shows how much decision weight INFERA shifted onto each working stream (summing to 100%). Offline sensors
                automatically receive <strong>0.000</strong>.
              </p>
            </div>
            <div className={styles.termCard}>
              <strong>2×2 &amp; Range Grid on GPS / IMU Cards</strong>
              <p>
                When Radar, IMU, or GPS lack hardware lock, INFERA displays a shared scene activity estimate built from
                surviving synchronized streams—representing scene context rather than raw GPS coordinates.
              </p>
            </div>
            <div className={styles.termCard}>
              <strong>JSD Conflict, MAE &amp; Gain (0.92x)</strong>
              <p>
                JSD measures cross-sensor disagreement. MAE measures reconstruction error when hardware returns; agreeing
                above 50% triggers <strong>REVALIDATED</strong> status.
              </p>
            </div>
          </div>
        </section>
      ) : null}

      {/* Expandable 3: AI Incident Briefing (Gemini or Deterministic System Brief) */}
      {aiResult?.explanation ? (
        <section className={styles.aiCard} aria-label="AI Incident Briefing">
          <div className={styles.drawerHead}>
            <div className={styles.drawerTitle}>
              <Sparkles size={15} className={styles.tealIcon} aria-hidden="true" />
              <strong>AI Incident Briefing</strong>
              <span className={styles.enginePill} data-mode={aiResult.mode}>
                {aiResult.mode === "gemini_llm" ? `Gemini · ${aiResult.model}` : "Deterministic System Brief"}
              </span>
            </div>
            <button
              type="button"
              className={styles.closeBtn}
              aria-label="Close AI explanation"
              onClick={() => setAiResult(null)}
            >
              <X size={14} aria-hidden="true" />
            </button>
          </div>

          <p className={styles.aiHeadline}>{aiResult.explanation.headline}</p>

          <div className={styles.aiGrid}>
            <div className={styles.aiCell}>
              <span className="sf-data-label">Sensor Availability &amp; Isolation</span>
              <p>{aiResult.explanation.sensor_story}</p>
            </div>
            <div className={styles.aiCell}>
              <span className="sf-data-label">Cross-Modal Reconstruction Scope</span>
              <p>{aiResult.explanation.reconstruction_explained}</p>
            </div>
          </div>

          <div className={styles.safetyBox}>
            <CheckCircle2 size={15} aria-hidden="true" />
            <span>{aiResult.explanation.safety_recommendation}</span>
          </div>

          {Array.isArray(aiResult.explanation.cited_metrics) && aiResult.explanation.cited_metrics.length > 0 ? (
            <div className={styles.citedRow}>
              <span className="sf-data-label">Verified Facts Cited:</span>
              {aiResult.explanation.cited_metrics.map((fact) => (
                <span key={fact} className={styles.factChip}>
                  {fact}
                </span>
              ))}
            </div>
          ) : null}
        </section>
      ) : null}
    </div>
  );
}
