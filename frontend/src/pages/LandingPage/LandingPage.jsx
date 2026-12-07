import { useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  BrainCircuit,
  ChartNoAxesCombined,
  Cpu,
  GitBranch,
  HeartPulse,
  Radio,
  RefreshCw,
  ScanSearch,
  Truck,
} from "lucide-react";

import { EvidenceBadge } from "../../components/EvidenceBadge/EvidenceBadge.jsx";
import { ProductBrand } from "../../components/ProductBrand/ProductBrand.jsx";
import { SensorConstellation } from "../../components/SensorConstellation/SensorConstellation.jsx";
import { ThemeToggle } from "../../components/ThemeToggle/ThemeToggle.jsx";
import { useDomainConfig } from "../../state/InferaContext.jsx";
import {
  PRODUCT_TAGLINE,
  PROJECT_NAME,
  SENSOR_STATE_LABELS,
  nextDemonstrationState,
} from "../../utils/sensorState.js";
import styles from "./LandingPage.module.css";

const CAPABILITIES = [
  {
    icon: ScanSearch,
    number: "01",
    title: "Detect",
    text: "Inspect missing, degraded, stale, malformed, and unsynchronized streams without turning absence into zero.",
  },
  {
    icon: GitBranch,
    number: "02",
    title: "Adapt",
    text: "Test changing modality availability and examine how hard-masked gated fusion shifts remaining evidence weights.",
  },
  {
    icon: BrainCircuit,
    number: "03",
    title: "Infer",
    text: "Keep model-estimated scene states strictly separated from directly observed sensor telemetry.",
  },
  {
    icon: ChartNoAxesCombined,
    number: "04",
    title: "Quantify",
    text: "Report temperature-calibrated Shannon entropy and abstain explicitly when eligible support collapses.",
  },
  {
    icon: RefreshCw,
    number: "05",
    title: "Recover",
    text: "Trace returned sensors through hysteresis validation windows before restoring full fusion contribution.",
  },
];

const INITIAL_DEMO_STATES = {
  rgb: "healthy",
  thermal: "healthy",
  lidar: "degraded",
  radar_cmht: "recovering",
  imu: "stale",
  gps: "missing",
};

function DomainGraphic({ kind }) {
  if (kind === "auto") {
    return (
      <svg viewBox="0 0 320 180" className={styles.domainSvg} aria-hidden="true">
        <defs>
          <radialGradient id="dom-auto" cx="50%" cy="55%" r="55%">
            <stop offset="0%" stopColor="var(--sf-teal)" stopOpacity="0.28" />
            <stop offset="100%" stopColor="var(--sf-teal)" stopOpacity="0" />
          </radialGradient>
        </defs>
        <rect width="320" height="180" fill="var(--sf-canvas)" />
        <circle cx="160" cy="98" r="78" fill="url(#dom-auto)" />
        <circle cx="160" cy="98" r="68" stroke="var(--sf-line)" strokeDasharray="3 6" fill="none" />
        <circle cx="160" cy="98" r="42" stroke="var(--sf-teal)" strokeOpacity="0.45" fill="none" />
        <path d="M160 98 L95 45 M160 98 L225 45" stroke="var(--sf-teal)" strokeWidth="1.5" strokeOpacity="0.65" />
        <rect x="132" y="76" width="56" height="44" rx="8" stroke="var(--sf-teal)" fill="var(--sf-surface-muted)" strokeWidth="1.6" />
        <circle cx="160" cy="98" r="6" fill="var(--sf-teal)" />
      </svg>
    );
  }
  if (kind === "robot") {
    return (
      <svg viewBox="0 0 320 180" className={styles.domainSvg} aria-hidden="true">
        <rect width="320" height="180" fill="var(--sf-canvas)" />
        <path d="M60 140 L125 82 L195 96 L250 56" stroke="var(--sf-blue)" strokeWidth="2.4" fill="none" />
        <circle cx="125" cy="82" r="7" fill="var(--sf-surface)" stroke="var(--sf-teal)" strokeWidth="2" />
        <circle cx="195" cy="96" r="7" fill="var(--sf-surface)" stroke="var(--sf-brass)" strokeWidth="2" />
        <circle cx="250" cy="56" r="5" fill="var(--sf-teal)" />
        <line x1="40" y1="140" x2="280" y2="140" stroke="var(--sf-line-strong)" strokeWidth="1.5" />
      </svg>
    );
  }
  if (kind === "health") {
    return (
      <svg viewBox="0 0 320 180" className={styles.domainSvg} aria-hidden="true">
        <rect width="320" height="180" fill="var(--sf-canvas)" />
        <path
          d="M20 96 L85 96 L104 60 L124 128 L142 74 L162 110 L182 96 L300 96"
          stroke="var(--sf-healthy)"
          strokeWidth="2.2"
          fill="none"
        />
        <line x1="162" y1="36" x2="162" y2="146" stroke="var(--sf-line)" strokeDasharray="3 5" />
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 320 180" className={styles.domainSvg} aria-hidden="true">
      <rect width="320" height="180" fill="var(--sf-canvas)" />
      <g stroke="var(--sf-line-strong)" strokeWidth="1.2">
        <line x1="80" y1="52" x2="160" y2="90" />
        <line x1="240" y1="52" x2="160" y2="90" />
        <line x1="80" y1="130" x2="160" y2="90" />
        <line x1="240" y1="130" x2="160" y2="90" />
      </g>
      {[
        [80, 52, "var(--sf-teal)"],
        [240, 52, "var(--sf-blue)"],
        [80, 130, "var(--sf-brass)"],
        [240, 130, "var(--sf-recovering)"],
        [160, 90, "var(--sf-teal)"],
      ].map(([cx, cy, fill], idx) => (
        <circle key={idx} cx={cx} cy={cy} r={idx === 4 ? 10 : 6} fill={fill} />
      ))}
    </svg>
  );
}

const APPLICATIONS = [
  {
    key: "auto",
    icon: Truck,
    title: "Clear Dusk · Exact-6 Fusion",
    text: "All 6 modalities align cleanly (dusk_clear_0). High-resolution camera, thermal, LiDAR, radar, IMU, and GPS reinforce scene consensus.",
    current: true,
    badge: "All 6 Synchronized",
  },
  {
    key: "robot",
    icon: Cpu,
    title: "Night Rain · Missing Radar Adaptation",
    text: "Synchronized Radar drops in night_rain_2. INFERA marks Radar UNAVAILABLE cleanly and re-allocates trust onto Thermal + LiDAR.",
    current: true,
    badge: "Graceful Fallback",
  },
  {
    key: "health",
    icon: HeartPulse,
    title: "Camera Glare / Motion Freeze",
    text: "Blinded or frozen cameras trigger pre-normalization Laplacian & motion-contradiction checks (RGB gate suppressed to 0.001) instead of poisoning fusion.",
    current: true,
    badge: "Pre-Norm Health Gate",
  },
  {
    key: "iot",
    icon: Radio,
    title: "Total Blackout · Fail-Safe ABSTAIN",
    text: "Zero eligible streams clamp logits strictly to uniform entropy (H = 1.000, ABSTAINED), refusing blind autonomous guesses.",
    current: true,
    badge: "Zero Hallucination",
  },
];

export function LandingPage() {
  const domain = useDomainConfig();
  const [demoStates, setDemoStates] = useState(INITIAL_DEMO_STATES);
  const [selectedSensor, setSelectedSensor] = useState(() => domain.sensorOrder[2] || domain.sensorOrder[0] || "lidar");
  const selectedState = demoStates[selectedSensor] || "healthy";

  const demoSensors = domain.sensorOrder.map((id, idx) => ({
    id,
    label: domain.getSensorShortLabel(id),
    state: demoStates[id] || (idx === 0 ? "healthy" : "healthy"),
  }));

  const handleCycleSensor = (id) => {
    setSelectedSensor(id);
    setDemoStates((curr) => ({
      ...curr,
      [id]: nextDemonstrationState(curr[id] || "healthy"),
    }));
  };

  return (
    <div className={styles.page}>
      <header className={styles.nav}>
        <ProductBrand subtitle={PRODUCT_TAGLINE} />
        <nav className={styles.navLinks} aria-label="Landing navigation">
          <a href="#capabilities" className={styles.navTextLink}>
            Capabilities
          </a>
          <a href="#extensions" className={styles.navTextLink}>
            Scenarios
          </a>
          <Link to="/overview" className="sf-btn-ghost">
            Live Console
          </Link>
          <Link to="/login" className="sf-btn-primary">
            Sign in
          </Link>
          <ThemeToggle />
        </nav>
      </header>

      <main>
        <section className={styles.hero} aria-labelledby="landing-hero-title">
          <div className={`${styles.heroCopyBlock} sf-animate-enter`}>
            <h1 className={styles.heroTitle} id="landing-hero-title">
              <span>What happens when a sensor goes silent?</span>
              <span className={styles.heroTitleAccent}>Intelligence beyond missing signals.</span>
            </h1>
            <p className={styles.heroCopy}>
              INFERA is an adaptive multimodal intelligence platform that detects sensor failures, evaluates the
              reliability of available streams, estimates missing information, and quantifies calibrated uncertainty —
              keeping observed telemetry strictly separate from AI inference.
            </p>
            <div className={styles.capPills} aria-label="Platform capabilities">
              {CAPABILITIES.map((c) => (
                <span key={c.title}>{c.title}</span>
              ))}
            </div>
            <div className={styles.ctaRow}>
              <Link to="/overview" className="sf-btn-primary">
                <span>Launch Console</span>
                <ArrowRight size={16} aria-hidden="true" />
              </Link>
              <Link to="/login" className="sf-btn-ghost">
                <span>Demo Sign in</span>
              </Link>
              <a href="#capabilities" className="sf-btn-ghost">
                <span>Explore Capabilities</span>
              </a>
            </div>
            <p className={styles.footnote}>
              Strict epistemic boundary: physical sensor health audits happen prior to normalization, while calibrated
              entropy triggers explicit ABSTAIN when evidence fails.
            </p>
          </div>

          <div className={`${styles.demoBox} sf-animate-stagger-2`}>
            <div className={styles.panelTopline}>
              <span>MULTIMODAL NETWORK / INTERACTIVE</span>
              <span className={styles.demoTag}>INTERACTIVE TELEMETRY PREVIEW</span>
            </div>
            <SensorConstellation
              sensors={demoSensors}
              onNodeClick={handleCycleSensor}
              focused={selectedSensor}
              interactiveLabel={(id) => `Cycle simulated state of ${domain.getSensorLabel(id)}`}
              legendNote="Select any node to cycle its simulated state · click Launch Console for live telemetry"
            />
            <div className={styles.demoReadout} aria-live="polite">
              <div>
                <span className="sf-data-label">Selected modality</span>
                <strong className={styles.selectedName}>{domain.getSensorLabel(selectedSensor)}</strong>
              </div>
              <span className="sf-badge" data-tone={selectedState}>
                <Activity size={12} aria-hidden="true" />
                <span>{SENSOR_STATE_LABELS[selectedState]}</span>
              </span>
            </div>
          </div>
        </section>

        <section id="capabilities" className={styles.section} aria-labelledby="capabilities-heading">
          <div className={styles.sectionHead}>
            <span className="sf-eyebrow">One intelligence layer / changing evidence</span>
            <h2 id="capabilities-heading">Built for the moment perception changes.</h2>
            <p>
              A domain-independent architecture for distinguishing what remains observable, what must be inferred, and
              how certain the model genuinely is.
            </p>
          </div>
          <div className={styles.featuresGrid}>
            {CAPABILITIES.map((cap) => {
              const Icon = cap.icon;
              return (
                <article key={cap.title} className={styles.featureCard}>
                  <div className={styles.featureTop}>
                    <Icon size={19} aria-hidden="true" />
                    <span>{cap.number}</span>
                  </div>
                  <h3>{cap.title}</h3>
                  <p>{cap.text}</p>
                </article>
              );
            })}
          </div>
        </section>

        <section id="extensions" className={styles.section} aria-labelledby="domains-heading">
          <div className={styles.sectionHead}>
            <span className="sf-eyebrow">Verified Failure Scenarios</span>
            <h2 id="domains-heading">Four edge regimes proven live in the console.</h2>
          </div>
          <div className={styles.appGrid}>
            {APPLICATIONS.map((app) => {
              const Icon = app.icon;
              return (
                <article key={app.key} className={styles.appCard}>
                  <DomainGraphic kind={app.key} />
                  <div className={styles.appTitleRow}>
                    <Icon size={16} className={styles.appIcon} aria-hidden="true" />
                    <h3>{app.title}</h3>
                  </div>
                  <p>{app.text}</p>
                  {app.badge ? <span className={styles.currentTag}>{app.badge}</span> : null}
                </article>
              );
            })}
          </div>
          <p className={styles.appNote}>
            Every scenario above can be inspected live on recorded multi-sensor frames inside Fault Stress Lab and Recovery
            Timeline.
          </p>
        </section>

        <section className={styles.section} aria-labelledby="evidence-heading">
          <div className={styles.sectionHead}>
            <span className="sf-eyebrow">Epistemic clarity by design</span>
            <h2 id="evidence-heading">Evidence never wears an inference’s label.</h2>
          </div>
          <div className={styles.principleGrid}>
            <article className={styles.principleCard}>
              <EvidenceBadge kind="observed" />
              <p>
                Telemetry directly verified from an actual synchronized sensor stream with its health status and
                timestamp delta intact.
              </p>
            </article>
            <article className={styles.principleCard}>
              <EvidenceBadge kind="inferred" />
              <p>
                Scene count predictions computed by the multimodal fusion network — never disguised as raw sensor
                observations.
              </p>
            </article>
            <article className={styles.principleCard}>
              <EvidenceBadge kind="abstained" />
              <p>
                Uncertainty remains bounded and explicit; when eligible inputs drop out or entropy rises, INFERA
                explicitly abstains.
              </p>
            </article>
          </div>
        </section>
      </main>

      <footer className={styles.foot}>
        <ProductBrand subtitle="Adaptive multimodal intelligence" />
        <span>
          {PROJECT_NAME} · {PRODUCT_TAGLINE}
        </span>
      </footer>
    </div>
  );
}
