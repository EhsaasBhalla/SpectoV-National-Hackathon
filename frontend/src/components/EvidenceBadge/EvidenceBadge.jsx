import { BrainCircuit, CircleHelp, Clock3, Eye, Minus, ShieldAlert } from "lucide-react";

import styles from "./EvidenceBadge.module.css";

export function evidenceKind(value) {
  const s = String(value || "").trim().toLowerCase();
  if (s.includes("observ") || s.includes("direct") || s.includes("measured")) return "observed";
  if (s.includes("stale")) return "stale";
  if (s.includes("abstain")) return "abstained";
  if (s.includes("uncertain") || s.includes("uncalibrated")) return "uncertain";
  if (s.includes("infer") || s.includes("estimat") || s.includes("predict")) return "inferred";
  return "unavailable";
}

const LABELS = {
  observed: "Observed",
  inferred: "Inferred",
  abstained: "Abstained",
  stale: "Stale",
  uncertain: "Uncertain",
  unavailable: "Unavailable",
};

const ICONS = {
  observed: Eye,
  inferred: BrainCircuit,
  abstained: ShieldAlert,
  stale: Clock3,
  uncertain: CircleHelp,
  unavailable: Minus,
};

export function EvidenceBadge({ kind, value, label }) {
  const resolved = kind || evidenceKind(value);
  const Icon = ICONS[resolved] || Minus;
  return (
    <span className={styles.badge} data-kind={resolved}>
      <Icon size={12} aria-hidden="true" />
      <span>{label || LABELS[resolved]}</span>
    </span>
  );
}
