import { ArrowUpRight } from "lucide-react";

import { useDomainConfig } from "../../state/InferaContext.jsx";
import { EvidenceBadge } from "../EvidenceBadge/EvidenceBadge.jsx";
import styles from "./ProvenanceTable.module.css";

export function ProvenanceTable({ fields = [], selectedFieldName = null, onSelectField }) {
  const domain = useDomainConfig();
  if (!Array.isArray(fields) || fields.length === 0) {
    return (
      <div className={styles.empty}>
        No provenance field records returned for the selected run yet.
      </div>
    );
  }

  return (
    <div className="sf-table-wrap">
      <table className="sf-table">
        <thead>
          <tr>
            <th>Output Field</th>
            <th>Count Bucket</th>
            <th>P(present)</th>
            <th>Boundary Status</th>
            <th>Uncertainty</th>
            <th>Supporting Streams</th>
          </tr>
        </thead>
        <tbody>
          {fields.map((row) => {
            const name = row.field || "Unknown";
            const active = selectedFieldName === name;
            const presenceText =
              row.presence_prob != null ? `${Math.round(Number(row.presence_prob) * 100)}%` : "ABSTAINED";
            const sources = Array.isArray(row.sources) ? row.sources : [];
            const score = row.uncertainty_score != null ? Number(row.uncertainty_score).toFixed(3) : "—";

            return (
              <tr key={name} className={active ? styles.selectedRow : undefined}>
                <td>
                  <button
                    type="button"
                    className={styles.fieldBtn}
                    aria-pressed={active}
                    onClick={() => onSelectField?.(row)}
                  >
                    <span>{name}</span>
                    <ArrowUpRight size={13} aria-hidden="true" />
                  </button>
                </td>
                <td className="sf-mono">{row.value ?? "ABSTAINED"}</td>
                <td className="sf-mono">{presenceText}</td>
                <td>
                  <EvidenceBadge value={row.information_state || row.status || "ABSTAINED"} />
                </td>
                <td className="sf-mono">
                  {row.uncertainty || "HIGH"} ({score})
                </td>
                <td>
                  {sources.length > 0 ? (
                    <div className={styles.sourceList}>
                      {sources.map((src) => (
                        <span key={src} className={styles.sourceChip} style={{ "--c": domain.getSensorColor(src) }}>
                          {domain.getSensorShortLabel(src)}
                        </span>
                      ))}
                    </div>
                  ) : (
                    <span className={styles.noneText}>none eligible</span>
                  )}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
