import { useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  Activity,
  Cpu,
  Database,
  Eye,
  FlaskConical,
  FolderKanban,
  GitBranch,
  Home,
  Layers,
  LogOut,
  Menu,
  RefreshCw,
  ShieldCheck,
  TrendingUp,
  UserCheck,
  X,
} from "lucide-react";

import { useInfera } from "../../state/InferaContext.jsx";
import { MissionTracker } from "../MissionTracker/MissionTracker.jsx";
import { ModelHealthBadge } from "../ModelHealthBadge/ModelHealthBadge.jsx";
import { ProductBrand } from "../ProductBrand/ProductBrand.jsx";
import styles from "./AppShell.module.css";

const NAV_ITEMS = [
  { to: "/overview", label: "Overview", icon: Layers, end: true },
  { to: "/sensor-monitor", label: "Sensor Monitor", icon: Eye },
  { to: "/profiles", label: "Profiles", icon: FolderKanban },
  { to: "/failure-lab", label: "Failure Lab", icon: FlaskConical },
  { to: "/provenance", label: "Provenance", icon: GitBranch },
  { to: "/recovery", label: "Recovery Timeline", icon: Activity },
  { to: "/models", label: "Model Manager", icon: Cpu },
  { to: "/evaluation", label: "Evaluation", icon: TrendingUp },
  { to: "/diagnostics", label: "Diagnostics", icon: ShieldCheck },
];

export function AppShell() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const {
    health,
    selectedDriveId,
    selectedSampleId,
    connected,
    loading,
    missions,
    currentUser,
    logoutAccount,
    refreshConnection,
  } = useInfera();

  const activeModel = health?.active_model;
  const dbMode = health?.database?.mode || "connecting";
  const dbConnected = Boolean(health?.database?.connected);
  const profile = health?.deploy_profile || "standard";

  return (
    <div className={styles.shell}>
      <aside className={styles.sidebar} data-open={mobileOpen ? "true" : "false"} aria-label="INFERA navigation">
        <div className={styles.sidebarTop}>
          <NavLink to="/" className={styles.brandLink} onClick={() => setMobileOpen(false)} title="Return to Landing">
            <ProductBrand compact subtitle="SenseFusion · SNH-AI-04" />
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

        <div className={styles.navBlock}>
          <div className={styles.navLabel}>Observatory Console</div>
          <nav className={styles.sideNav}>
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  end={item.end}
                  onClick={() => setMobileOpen(false)}
                  className={({ isActive }) =>
                    isActive ? `${styles.navLink} ${styles.navLinkActive}` : styles.navLink
                  }
                >
                  <Icon size={16} aria-hidden="true" />
                  <span>{item.label}</span>
                </NavLink>
              );
            })}
          </nav>
        </div>

        <div className={styles.missionWrap}>
          <MissionTracker missions={missions} />
        </div>

        <div className={styles.sideFoot}>
          <div className={styles.footRow}>
            <Database size={13} aria-hidden="true" />
            <span>
              DB: <strong>{dbConnected ? dbMode : "offline"}</strong> · Profile: <strong>{profile}</strong>
            </span>
          </div>
          {currentUser ? (
            <div className={styles.userRow}>
              <span className={styles.userIdentity}>
                <UserCheck size={12} aria-hidden="true" />
                <span>{currentUser.full_name} ({currentUser.role})</span>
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
              <span>{currentUser ? "Account" : "Sign in / Sign up"}</span>
            </NavLink>
          </div>
        </div>
      </aside>

      <div className={styles.main}>
        <header className={styles.topbar}>
          <div className={styles.topbarGroup}>
            <div className={styles.contextItem}>
              <span className="sf-data-label">Replay Context</span>
              <div className={styles.contextValue}>
                {selectedDriveId || "No drive selected"} · {selectedSampleId || "No sample"}
              </div>
            </div>
            <div className={`${styles.contextItem} ${styles.modelContext}`}>
              <span className="sf-data-label">Active Artifact</span>
              <div className={styles.contextValue}>
                {activeModel ? `${activeModel.model_ref} (${health?.model_source || "local"})` : "Standby (unloaded)"}
              </div>
            </div>
          </div>

          <div className={styles.topbarRight}>
            <button
              type="button"
              className="sf-btn-ghost"
              onClick={() => void refreshConnection()}
              disabled={loading}
              title="Refresh Flask & DB status"
            >
              <RefreshCw size={14} className={loading ? styles.spinning : ""} aria-hidden="true" />
              <span>Sync</span>
            </button>
            <ModelHealthBadge health={health} connected={connected} />
          </div>
        </header>

        <main className={styles.pageContainer}>
          <Outlet />
        </main>
      </div>
    </div>
  );
}
