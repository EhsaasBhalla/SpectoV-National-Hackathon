import { AlertTriangle, CheckCircle2, CloudOff, Loader2 } from "lucide-react";

import styles from "./ModelHealthBadge.module.css";

export function ModelHealthBadge({ health, connected = false, loading = false }) {
  let tone = "offline";
  let label = "OFFLINE";
  let Icon = CloudOff;

  if (loading && !health) {
    tone = "connecting";
    label = "CONNECTING...";
    Icon = Loader2;
  } else if (connected && health) {
    if (health.model_ready && health.database?.connected) {
      tone = "ready";
      label = "API + DB READY";
      Icon = CheckCircle2;
    } else {
      tone = "degraded";
      label = "DEGRADED STANDBY";
      Icon = AlertTriangle;
    }
  }

  return (
    <div className={styles.pill} data-tone={tone} title={health?.last_error || label}>
      <span className={`${styles.dot} ${tone === "ready" ? "sf-pulse-live" : ""}`} aria-hidden="true" />
      <Icon size={13} aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}
