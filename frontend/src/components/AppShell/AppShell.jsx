import { useEffect, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import {
  Activity,
  Cpu,
  Download,
  Eye,
  FlaskConical,
  GitBranch,
  Home,
  Layers,
  LogIn,
  LogOut,
  Menu,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  TrendingUp,
  User,
  X,
} from "lucide-react";

import { downloadProjectReportPdf } from "../../api/evaluation.js";
import { useInfera } from "../../state/InferaContext.jsx";
import { ProductBrand } from "../ProductBrand/ProductBrand.jsx";
import { ThemeToggle } from "../ThemeToggle/ThemeToggle.jsx";
import styles from "./AppShell.module.css";

const SIDEBAR_STORAGE_KEY = "infera_sidebar_collapsed";

function readInitialSidebarCollapsed() {
  try {
    return window.localStorage.getItem(SIDEBAR_STORAGE_KEY) === "true";
  } catch {
    return false;
  }
}

function _compactSelectLabel(raw, maxLen = 17) {
  const txt = String(raw || "");
  if (txt.length <= maxLen) return txt;
  const trimmed = txt.replace(/^drive_/, "");
  if (trimmed.length <= maxLen) return trimmed;
  const tailLen = Math.min(10, Math.floor(maxLen / 2));
  const headLen = Math.max(3, maxLen - tailLen - 1);
  return `${trimmed.slice(0, headLen)}…${trimmed.slice(-tailLen)}`;
}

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
  const [sidebarCollapsed, setSidebarCollapsed] = useState(readInitialSidebarCollapsed);
  const [discordTooltip, setDiscordTooltip] = useState(null);
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const location = useLocation();

  useEffect(() => {
    try {
      window.scrollTo({ top: 0, behavior: "auto" });
    } catch {
      // jsdom test environments ignore window.scrollTo
    }
  }, [location.pathname]);
  const {
    health,
    domainConfig,
    drives,
    samples,
    selectedDriveId,
    setSelectedDriveId,
    selectedSampleId,
    setSelectedSampleId,
    selectedRunId,
    latestInference,
    latestRecovery,
    policyTau,
    connected,
    loading,
    currentUser,
    sessionNotice,
    clearSessionNotice,
    logoutAccount,
    refreshConnection,
  } = useInfera();

  const monitorTitle = domainConfig?.isDefaultCmht
    ? "6-Stream Telemetry"
    : domainConfig?.terminology?.monitor_title || `${domainConfig?.sensorOrder?.length || 6}-Stream Telemetry`;
  const seqLabel = domainConfig?.terminology?.sequence_label || "Drive";
  const sampleLabel = domainConfig?.terminology?.sample_label || "Frame";

  const navGroups = NAV_GROUPS.map((g) => ({
    ...g,
    items: g.items.map((it) =>
      it.to === "/sensor-monitor" ? { ...it, label: monitorTitle } : it,
    ),
  }));

  useEffect(() => {
    try {
      window.localStorage.setItem(SIDEBAR_STORAGE_KEY, sidebarCollapsed ? "true" : "false");
    } catch {
      // Ignore storage unavailability cleanly
    }
    if (!sidebarCollapsed) {
      setDiscordTooltip(null);
    }
  }, [sidebarCollapsed]);

  const showRailTip = (el, label, groupLabel = "") => {
    if (!sidebarCollapsed || !el || typeof el.getBoundingClientRect !== "function") return;
    if (typeof window !== "undefined" && window.innerWidth <= 960) return;
    const rect = el.getBoundingClientRect();
    setDiscordTooltip({
      label,
      groupLabel,
      top: rect.top + rect.height / 2,
      left: rect.right + 14,
    });
  };

  const hideRailTip = () => setDiscordTooltip(null);

  const _resolveRouteReportRequest = () => {
    const path = location.pathname || "/";
    if (path.startsWith("/evaluation") || path.startsWith("/profiles")) {
      return {
        params: { scope: "policy", policyTau },
        title: "Download Dataset Contracts & Abstention Policy Report (PDF)",
      };
    }
    if (path.startsWith("/recovery")) {
      return {
        params: { scope: "recovery", sampleId: selectedSampleId, simId: latestRecovery?.sim_id },
        title: "Download Recovery Hysteresis & Revalidation Report (PDF)",
      };
    }
    if (path.startsWith("/models") || path.startsWith("/diagnostics")) {
      return {
        params: { scope: "models", policyTau },
        title: "Download Model Registry & SHA-256 Governance Report (PDF)",
      };
    }
    if (path.startsWith("/sensor-monitor")) {
      const frameRunId = latestInference?.sample_id === selectedSampleId ? latestInference.run_id : undefined;
      return {
        params: { scope: "incident", sampleId: selectedSampleId, runId: frameRunId },
        title: "Download Synchronized Frame Telemetry Audit Report (PDF)",
      };
    }
    if (path.startsWith("/failure-lab")) {
      const labRunId = (latestInference?.sample_id === selectedSampleId ? latestInference.run_id : null) || selectedRunId;
      return {
        params: { scope: "incident", sampleId: selectedSampleId, runId: labRunId },
        title: "Download Fault Stress & Counterfactual Report (PDF)",
      };
    }
    if (path.startsWith("/provenance")) {
      return {
        params: { scope: "incident", sampleId: selectedSampleId, runId: selectedRunId || latestInference?.run_id },
        title: "Download Provenance & Epistemic Boundary Report (PDF)",
      };
    }
    const overviewRunId = (latestInference?.sample_id === selectedSampleId ? latestInference.run_id : null) || selectedRunId;
    return {
      params: {
        scope: "incident",
        sampleId: selectedSampleId,
        runId: overviewRunId,
        simId: latestRecovery?.sim_id,
      },
      title: "Download Operational Sensor Incident & Epistemic Audit Report (PDF)",
    };
  };

  const reportRequestSpec = _resolveRouteReportRequest();

  const handleDownloadReport = async () => {
    setDownloadingPdf(true);
    try {
      await downloadProjectReportPdf(reportRequestSpec.params);
    } catch {
      // Handled gracefully cleanly via browser/UI without crashing nav
    } finally {
      setDownloadingPdf(false);
    }
  };

  const activeModel = health?.active_model;
  const userInitial = currentUser?.full_name ? currentUser.full_name.trim().charAt(0).toUpperCase() : "O";

  return (
    <div className={styles.shell} data-collapsed={sidebarCollapsed ? "true" : "false"}>
      <aside
        className={styles.sidebar}
        data-open={mobileOpen ? "true" : "false"}
        data-collapsed={sidebarCollapsed ? "true" : "false"}
        aria-label="INFERA navigation"
      >
        <div className={styles.sidebarTop}>
          <NavLink
            to="/"
            className={styles.brandLink}
            onClick={() => {
              setMobileOpen(false);
              hideRailTip();
            }}
            onMouseEnter={(e) => showRailTip(e.currentTarget, "INFERA Home", "Platform")}
            onMouseLeave={hideRailTip}
            onFocus={(e) => showRailTip(e.currentTarget, "INFERA Home", "Platform")}
            onBlur={hideRailTip}
            title="Return to Platform Overview"
          >
            <ProductBrand compact subtitle="Adaptive Perception" iconOnly={sidebarCollapsed} />
          </NavLink>

          <button
            type="button"
            className={styles.collapseBtn}
            onClick={() => {
              hideRailTip();
              setSidebarCollapsed((prev) => !prev);
            }}
            onMouseEnter={(e) => showRailTip(e.currentTarget, sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar")}
            onMouseLeave={hideRailTip}
            aria-expanded={!sidebarCollapsed}
            aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            title={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            data-testid="sidebar-collapse-btn"
          >
            {sidebarCollapsed ? <PanelLeftOpen size={15} /> : <PanelLeftClose size={15} />}
          </button>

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
          {navGroups.map((grp, grpIdx) => (
            <div key={grp.section} className={styles.navBlock}>
              {sidebarCollapsed ? (
                grpIdx > 0 ? <div className={styles.railDivider} aria-hidden="true" /> : null
              ) : (
                <div className={styles.navLabel}>{grp.section}</div>
              )}
              <div className={styles.sideNav}>
                {grp.items.map((item) => {
                  const Icon = item.icon;
                  const active = item.matchPaths.includes(location.pathname);
                  return (
                    <NavLink
                      key={item.to}
                      to={item.to}
                      onClick={() => setMobileOpen(false)}
                      onMouseEnter={(e) => showRailTip(e.currentTarget, item.label, grp.section)}
                      onMouseLeave={hideRailTip}
                      onFocus={(e) => showRailTip(e.currentTarget, item.label, grp.section)}
                      onBlur={hideRailTip}
                      aria-label={item.label}
                      className={active ? `${styles.navLink} ${styles.navLinkActive}` : styles.navLink}
                    >
                      <Icon size={sidebarCollapsed ? 18 : 16} aria-hidden="true" />
                      <span className={sidebarCollapsed ? styles.srOnly : styles.navText}>{item.label}</span>
                    </NavLink>
                  );
                })}
              </div>
            </div>
          ))}
        </nav>

        <div className={styles.sideFoot}>
          {sidebarCollapsed ? (
            <div className={styles.railFoot}>
              {currentUser ? (
                <>
                  <NavLink
                    to="/login"
                    className={styles.railAvatarBtn}
                    onMouseEnter={(e) => showRailTip(e.currentTarget, `${currentUser.full_name} · Signed in`, currentUser.role)}
                    onMouseLeave={hideRailTip}
                    onFocus={(e) => showRailTip(e.currentTarget, `${currentUser.full_name} · Signed in`, currentUser.role)}
                    onBlur={hideRailTip}
                    aria-label={`${currentUser.full_name} account`}
                  >
                    <span>{userInitial}</span>
                  </NavLink>
                  <button
                    type="button"
                    className={styles.railFootBtnDanger}
                    onClick={() => void logoutAccount()}
                    onMouseEnter={(e) => showRailTip(e.currentTarget, "Sign out", "Session")}
                    onMouseLeave={hideRailTip}
                    onFocus={(e) => showRailTip(e.currentTarget, "Sign out", "Session")}
                    onBlur={hideRailTip}
                    aria-label="Sign out"
                  >
                    <LogOut size={16} aria-hidden="true" />
                  </button>
                </>
              ) : (
                <NavLink
                  to="/login"
                  className={styles.railFootBtn}
                  onMouseEnter={(e) => showRailTip(e.currentTarget, "Sign in", "Operator Account")}
                  onMouseLeave={hideRailTip}
                  onFocus={(e) => showRailTip(e.currentTarget, "Sign in", "Operator Account")}
                  onBlur={hideRailTip}
                  aria-label="Sign in"
                >
                  <LogIn size={16} aria-hidden="true" />
                </NavLink>
              )}
              <NavLink
                to="/"
                className={styles.railFootBtn}
                onMouseEnter={(e) => showRailTip(e.currentTarget, "Platform Home", "Navigation")}
                onMouseLeave={hideRailTip}
                onFocus={(e) => showRailTip(e.currentTarget, "Platform Home", "Navigation")}
                onBlur={hideRailTip}
                aria-label="Platform Home"
              >
                <Home size={16} aria-hidden="true" />
              </NavLink>
            </div>
          ) : (
            <div className={styles.accountSheet}>
              {currentUser ? (
                <div className={styles.chromeAccountRow}>
                  <div className={styles.avatarCircle} aria-hidden="true">
                    {userInitial}
                  </div>
                  <div className={styles.accountMeta}>
                    <span className={styles.accountName} title={`${currentUser.full_name} (${currentUser.role})`}>
                      {currentUser.full_name}
                    </span>
                    <span className={styles.signedPill}>Signed in</span>
                  </div>
                  <button
                    type="button"
                    className={styles.iconSignOutBtn}
                    onClick={() => void logoutAccount()}
                    aria-label="Sign out"
                    title="Sign out"
                  >
                    <LogOut size={14} aria-hidden="true" />
                  </button>
                </div>
              ) : (
                <NavLink to="/login" onClick={() => setMobileOpen(false)} className={styles.chromeGuestRow}>
                  <div className={styles.avatarCircleMuted} aria-hidden="true">
                    <User size={13} />
                  </div>
                  <span>Operator Sign in</span>
                  <span className={styles.guestPill}>Guest</span>
                </NavLink>
              )}

              <div className={styles.footDivider} aria-hidden="true" />

              <div className={styles.footLinks}>
                <NavLink to="/" onClick={() => setMobileOpen(false)} className={styles.footLink}>
                  <Home size={12} aria-hidden="true" />
                  <span>Platform Home</span>
                </NavLink>
                <NavLink to="/login" onClick={() => setMobileOpen(false)} className={styles.footLink}>
                  <span>{currentUser ? "Account" : "Create account"}</span>
                </NavLink>
              </div>
            </div>
          )}
        </div>
      </aside>

      {sidebarCollapsed && discordTooltip ? (
        <div
          className={styles.discordTooltip}
          style={{ top: `${discordTooltip.top}px`, left: `${discordTooltip.left}px` }}
          role="tooltip"
          data-testid="discord-rail-tooltip"
        >
          {discordTooltip.groupLabel ? <span className={styles.tooltipGroup}>{discordTooltip.groupLabel}</span> : null}
          <span className={styles.tooltipLabel}>{discordTooltip.label}</span>
        </div>
      ) : null}

      <div className={styles.main}>
        <header className={styles.topbar}>
          <div className={styles.topbarGroup}>
            <div className={styles.contextPickers}>
              <label className={styles.pickerItem} title={selectedDriveId || ""}>
                <span className={styles.pickerLabel}>{seqLabel}</span>
                <select
                  className={styles.headerSelect}
                  aria-label="Active drive context"
                  value={selectedDriveId}
                  onChange={(e) => setSelectedDriveId(e.target.value)}
                >
                  {drives.length === 0 && <option value="">No {seqLabel.toLowerCase()}</option>}
                  {drives.map((d) => (
                    <option key={d.drive_id} value={d.drive_id}>
                      {_compactSelectLabel(d.drive_id, 16)}
                    </option>
                  ))}
                </select>
              </label>

              <label className={styles.pickerItem} title={selectedSampleId || ""}>
                <span className={styles.pickerLabel}>{sampleLabel}</span>
                <select
                  className={styles.headerSelect}
                  aria-label="Active frame context"
                  value={selectedSampleId}
                  onChange={(e) => setSelectedSampleId(e.target.value)}
                >
                  {samples.length === 0 && <option value="">No {sampleLabel.toLowerCase()}</option>}
                  {samples.map((s) => (
                    <option key={s.sample_id} value={s.sample_id}>
                      {_compactSelectLabel(s.sample_id, 15)}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <div className={`${styles.modelChip} ${styles.modelContext}`}>
              <Cpu size={13} aria-hidden="true" />
              <span>{activeModel ? `${activeModel.model_ref} (${health?.model_source || "local"})` : "Standby"}</span>
            </div>
          </div>

          <div className={styles.topbarRight}>
            <button
              type="button"
              className={`sf-btn-ghost ${styles.topbarBtn}`}
              onClick={() => void handleDownloadReport()}
              disabled={!connected || downloadingPdf}
              title={reportRequestSpec.title}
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
            <ThemeToggle />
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
