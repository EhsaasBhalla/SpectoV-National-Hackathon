import { useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  Cpu,
  Database,
  Download,
  Eye,
  FlaskConical,
  GitBranch,
  Home,
  Layers,
  LogOut,
  Menu,
  RefreshCw,
  TrendingUp,
  UserCheck,
  X,
} from "lucide-react";

import { downloadProjectReportPdf } from "../../api/evaluation.js";
import { useInfera } from "../../state/InferaContext.jsx";
import { ModelHealthBadge } from "../ModelHealthBadge/ModelHealthBadge.jsx";
import { ProductBrand } from "../ProductBrand/ProductBrand.jsx";
import { ThemeToggle } from "../ThemeToggle/ThemeToggle.jsx";
import styles from "./AppShell.module.css";

const NAV_GROUPS = [
  {
    section: "Live Perception",
    items: [
      { to: "/overview", matchPaths: ["/overview"], label: "Live Console", icon: Layers },
      { to: "/sensor-monitor", matchPaths: ["/sensor-monitor"], label: "6-Stream Telemetry", icon: Eye },
    ],
  },
  {
    section: "Safety & Forensics",
    items: [
      { to: "/failure-lab", matchPaths: ["/failure-lab"], label: "Fault Stress Lab", icon: FlaskConical },
      { to: "/recovery", matchPaths: ["/recovery"], label: "Recovery Timeline", icon: Activity },
      { to: "/provenance", matchPaths: ["/provenance"], label: "Provenance Audit", icon: GitBranch },
    ],
  },
  {
    section: "Governance & Benchmarks",
    items: [
      { to: "/evaluation", matchPaths: ["/evaluation", "/profiles"], label: "Evaluation & Contracts", icon: TrendingUp },
      { to: "/models", matchPaths: ["/models", "/diagnostics"], label: "Models & Runtime", icon: Cpu },
    ],
  },
];

export function AppShell() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const location = useLocation();
  const {
    health,
    drives,
    samples,
    selectedDriveId,
    setSelectedDriveId,
    selectedSampleId,
    setSelectedSampleId,
    selectedRunId,
    latestRecovery,
    connected,
    loading,
    currentUser,
    sessionNotice,
    clearSessionNotice,
    logoutAccount,
    refreshConnection,
  } = useInfera();

  const handleDownloadReport = async () => {
    setDownloadingPdf(true);
    try {
      await downloadProjectReportPdf({
        sampleId: selectedSampleId,
        runId: selectedRunId,
        simId: latestRecovery?.sim_id,
      });
    } catch {
      // Handled gracefully cleanly via browser/UI without crashing nav
    } finally {
      setDownloadingPdf(false);
    }
  };

  const activeModel = health?.active_model;
  const dbMode = health?.database?.mode || "connecting";
  const dbConnected = Boolean(health?.database?.connected);
  const profile = health?.deploy_profile || "standard";

  return (
    <div className={styles.shell}>
      <aside className={styles.sidebar} data-open={mobileOpen ? "true" : "false"} aria-label="INFERA navigation">
        <div className={styles.sidebarTop}>
          <NavLink to="/" className={styles.brandLink} onClick={() => setMobileOpen(false)} title="Return to Platform Overview">
            <ProductBrand compact subtitle="Adaptive Perception" />
          </NavLink>

          <button
            type="button"
            className={styles.mobileMenuBtn}
            onClick={() => setMobileOpen((prev) => !prev)}
            aria-expanded={mobileOpen}
            aria-label="Toggle navigation menu"
          >
            {mobileOpen ? <X size={18} /> : <Menu size={18} />}
          </button>
        </div>

        <nav className={styles.navStack} aria-label="Primary console workflow">
          {NAV_GROUPS.map((grp) => (
            <div key={grp.section} className={styles.navBlock}>
              <div className={styles.navLabel}>{grp.section}</div>
              <div className={styles.sideNav}>
                {grp.items.map((item) => {
                  const Icon = item.icon;
                  const active = item.matchPaths.includes(location.pathname);
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      onClick={() => setMobileOpen(false)}
                      className={active ? `${styles.navLink} ${styles.navLinkActive}` : styles.navLink}
                    >
                      <Icon size={16} aria-hidden="true" />
                      <span>{item.label}</span>
                    </NavLink>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className={styles.sideFoot}>
          <div className={styles.footRow}>
            <Database size={13} aria-hidden="true" />
            <span>
              <strong>{dbConnected ? (dbMode === "postgres" ? "PostgreSQL" : dbMode.toUpperCase()) : "Offline"}</strong> ·{" "}
              {profile}
            </span>
          </div>
          {currentUser ? (
            <div className={styles.userRow}>
              <span className={styles.userIdentity} title={`${currentUser.full_name} (${currentUser.role})`}>
                <UserCheck size={12} aria-hidden="true" />
                <span>{currentUser.full_name}</span>
              </span>
              <button
                type="button"
                className={styles.logoutBtn}
                onClick={() => void logoutAccount()}
                title="Revoke active session"
              >
                <LogOut size={11} aria-hidden="true" />
                <span>Sign out</span>
              </button>
            </div>
          ) : null}
          <div className={styles.footLinks}>
            <NavLink to="/" onClick={() => setMobileOpen(false)} className={styles.footLink}>
              <Home size={11} aria-hidden="true" />
              <span>Platform Home</span>
            </NavLink>
            <NavLink to="/login" onClick={() => setMobileOpen(false)} className={styles.footLink}>
              <span>{currentUser ? "Account" : "Sign in"}</span>
            </NavLink>
          </div>
        </div>
      </aside>

      <div className={styles.main}>
        <header className={styles.topbar}>
          <div className={styles.topbarGroup}>
            <div className={styles.contextPickers}>
              <label className={styles.pickerItem}>
                <span className="sf-data-label">Active Drive</span>
                <select
                  className={styles.headerSelect}
                  aria-label="Active drive context"
                  value={selectedDriveId}
                  onChange={(e) => setSelectedDriveId(e.target.value)}
                >
                  {drives.length === 0 && <option value="">No drive</option>}
                  {drives.map((d) => (
                    <option key={d.drive_id} value={d.drive_id}>
                      {d.drive_id}
                    </option>
                  ))}
                </select>
              </label>

              <label className={styles.pickerItem}>
                <span className="sf-data-label">Frame</span>
                <select
                  className={styles.headerSelect}
                  aria-label="Active frame context"
                  value={selectedSampleId}
                  onChange={(e) => setSelectedSampleId(e.target.value)}
                >
                  {samples.length === 0 && <option value="">No frame</option>}
                  {samples.map((s) => (
                    <option key={s.sample_id} value={s.sample_id}>
                      {s.sample_id}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className={`${styles.contextItem} ${styles.modelContext}`}>
              <span className="sf-data-label">Active Model</span>
              <div className={styles.contextValue}>
                {activeModel ? `${activeModel.model_ref} (${health?.model_source || "local"})` : "Standby"}
              </div>
            </div>
          </div>

          <div className={styles.topbarRight}>
            <ThemeToggle />
            <button
              type="button"
              className={`sf-btn-ghost ${styles.topbarBtn}`}
              onClick={() => void handleDownloadReport()}
              disabled={!connected || downloadingPdf}
              title="Download operational sensor incident and epistemic audit report (PDF)"
            >
              <Download size={14} aria-hidden="true" />
              <span>{downloadingPdf ? "Generating PDF..." : "Download Audit Report (PDF)"}</span>
            </button>
            <button
              type="button"
              className={`sf-btn-ghost ${styles.topbarBtn}`}
              onClick={() => void refreshConnection()}
              disabled={loading}
              title="Refresh API and model state"
            >
              <RefreshCw size={14} className={loading ? styles.spinning : ""} aria-hidden="true" />
              <span>Sync</span>
            </button>
            <ModelHealthBadge health={health} connected={connected} loading={loading} />
          </div>
        </header>

        {sessionNotice ? (
          <div className={styles.sessionBanner} role="status">
            <span>{sessionNotice}</span>
            <button
              type="button"
              className={styles.sessionDismiss}
              onClick={clearSessionNotice}
              aria-label="Dismiss session notification"
            >
              Dismiss
            </button>
          </div>
        ) : null}

        <main className={styles.pageContainer}>
          <Outlet />
        </main>
      </div>
    </div>
  );
}
