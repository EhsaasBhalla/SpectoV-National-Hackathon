import { EvidenceBadge } from "../EvidenceBadge/EvidenceBadge.jsx";
import styles from "./SceneStateCard.module.css";

const BUCKETS = ["0", "1", "2+"];

export function SceneStateCard({ classNameLabel, entry }) {
  const info = entry || {};
  const status = info.information_state || info.status || "ABSTAINED";
  const isAbstained = status === "ABSTAINED" || (status === "UNCERTAIN" && info.count_bucket === "ABSTAINED");
  const bucket = info.count_bucket || "ABSTAINED";
  const probs = info.bucket_probs || {};
  const presencePct = info.presence_prob != null ? Math.round(Number(info.presence_prob) * 100) : null;
  const uncertaintyBand = String(info.uncertainty || "HIGH").toUpperCase();
  const sources = Array.isArray(info.sources) ? info.sources : [];

  return (
    <article className={styles.card} data-abstained={isAbstained ? "true" : "false"}>
      <div className={styles.head}>
        <div>
          <h3 className={styles.title}>{classNameLabel}</h3>
          <span className={styles.bucketRow}>
            Bucket: <strong className="sf-mono">{bucket}</strong> · Band:{" "}
            <span className="sf-mono">{uncertaintyBand}</span>
          </span>
        </div>
        <EvidenceBadge value={status} />
      </div>

      <div className={styles.presenceBox}>
        <div className={styles.presenceLabelRow}>
          <span className={styles.metaLabel}>Derived P(present)</span>
          <strong className={styles.presenceVal}>{presencePct != null ? `${presencePct}%` : "ABSTAINED"}</strong>
        </div>
        <div className={styles.presenceTrack}>
          <div className={styles.presenceFill} style={{ width: `${presencePct ?? 0}%` }} />
        </div>
      </div>

      <div className={styles.bucketList} aria-label={`${classNameLabel} count bucket probabilities`}>
        {BUCKETS.map((b) => {
          const p = probs[b] != null ? Number(probs[b]) : 0;
          const pct = Math.round(Math.max(0, Math.min(1, p)) * 100);
          const isWinner = !isAbstained && bucket === b;
          return (
            <div key={b} className={styles.bucketItem} data-winner={isWinner ? "true" : "false"}>
              <span className={styles.bucketKey}>{b}</span>
              <div className={styles.bucketTrack}>
                <div className={styles.bucketFill} style={{ width: `${pct}%` }} />
              </div>
              <span className={styles.bucketPct}>{pct}%</span>
            </div>
          );
        })}
      </div>

      <div className={styles.sourcesRow}>
        <span className={styles.metaLabel}>Sources:</span>
        {sources.length > 0 ? (
          <div className={styles.sourcePills}>
            {sources.map((s) => (
              <span key={s} className={styles.sourceChip}>
                {s}
              </span>
            ))}
          </div>
        ) : (
          <span className={styles.noSource}>none eligible</span>
        )}
      </div>
    </article>
  );
}
