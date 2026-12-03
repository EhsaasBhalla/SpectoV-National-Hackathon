import { ArrowLeft, CheckCircle2, Clock3 } from "lucide-react";
import { Link } from "react-router-dom";

import { useInfera } from "../../state/InferaContext.jsx";
import styles from "./UpcomingModulePage.module.css";

export function UpcomingModulePage({ title, endpointHint, summary }) {
  const { health } = useInfera();

  return (
    <section className={`${styles.panel} sf-card sf-animate-enter`}>
      <div className={styles.topRow}>
        <span className="sf-eyebrow">Module Route Scaffold</span>
        <span className="sf-badge" data-tone={health?.api_ready ? "healthy" : "unknown"}>
          <Clock3 size={12} />
          <span>Scheduled Next</span>
        </span>
      </div>

      <h1 className={styles.title}>{title}</h1>
      <p className={styles.copy}>{summary}</p>

      <div className={styles.apiStatus}>
        <CheckCircle2 size={15} className={styles.icon} />
        <span>
          Backend REST contract <code className="sf-mono">{endpointHint}</code> is live and ready in Flask (
          {health?.status || "checking"}).
        </span>
      </div>

      <div className={styles.actions}>
        <Link to="/overview" className="sf-btn-primary">
          <ArrowLeft size={15} />
          <span>Return to Overview Console</span>
        </Link>
      </div>
    </section>
  );
}
