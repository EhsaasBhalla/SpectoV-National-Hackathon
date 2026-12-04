import { useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Building2,
  Check,
  Eye,
  EyeOff,
  Lock,
  Mail,
  User,
  UserPlus,
} from "lucide-react";
import { Link, useNavigate } from "react-router-dom";

import { ProductBrand } from "../../components/ProductBrand/ProductBrand.jsx";
import { SensorConstellation } from "../../components/SensorConstellation/SensorConstellation.jsx";
import { ThemeToggle } from "../../components/ThemeToggle/ThemeToggle.jsx";
import { useInfera } from "../../state/InferaContext.jsx";
import { CHALLENGE_LABEL, PRODUCT_TAGLINE, SENSOR_IDS, SENSOR_SHORT_LABELS } from "../../utils/sensorState.js";
import styles from "./LoginPage.module.css";

const DEMO_SENSORS = SENSOR_IDS.map((id) => ({
  id,
  label: SENSOR_SHORT_LABELS[id],
  state: "healthy",
  statusLabel: "Ready",
}));

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]{2,}$/;

export function validateAuthFields(mode, form) {
  const errors = {};
  const email = String(form.email || "").trim().toLowerCase();
  const password = String(form.password || "");

  if (!email) {
    errors.email = "Email address is required.";
  } else if (email.length > 160 || !EMAIL_RE.test(email)) {
    errors.email = "Enter a valid email address (e.g. name@domain.com).";
  }

  if (mode === "signup") {
    const cleanName = String(form.fullName || "").trim().replace(/\s+/g, " ");
    if (!cleanName) {
      errors.full_name = "Full name is required.";
    } else if (cleanName.length < 2 || cleanName.length > 80) {
      errors.full_name = "Full name must be between 2 and 80 characters.";
    }

    if (!password) {
      errors.password = "Password is required.";
    } else if (password.length < 8 || password.length > 128) {
      errors.password = "Password must be between 8 and 128 characters.";
    } else if (!/[A-Z]/.test(password)) {
      errors.password = "Password must include at least one uppercase letter.";
    } else if (!/[a-z]/.test(password)) {
      errors.password = "Password must include at least one lowercase letter.";
    } else if (!/\d/.test(password)) {
      errors.password = "Password must include at least one digit.";
    }

    if (String(form.confirmPassword || "") !== password) {
      errors.confirm_password = "Passwords do not match.";
    }
  } else if (!password) {
    errors.password = "Password is required.";
  }

  return errors;
}

export function LoginPage() {
  const navigate = useNavigate();
  const { loginAccount, registerAccount, currentUser, sessionNotice, clearSessionNotice, logoutAccount } =
    useInfera();

  const [mode, setMode] = useState("signin");
  const [form, setForm] = useState({
    fullName: "",
    email: "",
    password: "",
    confirmPassword: "",
    organization: "",
    role: "operator",
  });
  const [fieldErrors, setFieldErrors] = useState({});
  const [submitError, setSubmitError] = useState("");
  const [statusNote, setStatusNote] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [showPw, setShowPw] = useState(false);
  const [showConfirmPw, setShowConfirmPw] = useState(false);

  const switchMode = (nextMode) => {
    setMode(nextMode);
    setFieldErrors({});
    setSubmitError("");
    setStatusNote("");
  };

  const updateField = (key, value, serverFieldKey) => {
    setForm((prev) => ({ ...prev, [key]: value }));
    if (fieldErrors[serverFieldKey || key]) {
      setFieldErrors((prev) => {
        const next = { ...prev };
        delete next[serverFieldKey || key];
        return next;
      });
    }
    if (submitError) setSubmitError("");
  };

  const passwordRules = [
    { label: "8+ characters", met: form.password.length >= 8 },
    { label: "Uppercase", met: /[A-Z]/.test(form.password) },
    { label: "Lowercase", met: /[a-z]/.test(form.password) },
    { label: "Digit", met: /\d/.test(form.password) },
  ];

  const handleSubmit = async (event) => {
    event.preventDefault();
    setSubmitError("");
    setStatusNote("");

    const clientErrors = validateAuthFields(mode, form);
    if (Object.keys(clientErrors).length > 0) {
      setFieldErrors(clientErrors);
      setSubmitError("Please resolve the highlighted validation errors.");
      return;
    }

    setSubmitting(true);
    try {
      if (mode === "signup") {
        await registerAccount({
          fullName: form.fullName,
          email: form.email,
          password: form.password,
          confirmPassword: form.confirmPassword,
          organization: form.organization || "INFERA Observatory",
          role: form.role,
        });
      } else {
        await loginAccount({
          email: form.email,
          password: form.password,
        });
      }
      navigate("/overview");
    } catch (err) {
      if (err?.fields) {
        setFieldErrors(err.fields);
      }
      setSubmitError(err?.message || "Authentication request failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleDemoLogin = async () => {
    setMode("signin");
    setFieldErrors({});
    setSubmitError("");
    setStatusNote("");
    setForm((prev) => ({
      ...prev,
      email: "demo@infera.ai",
      password: "InferaDemo1",
    }));
    setSubmitting(true);
    try {
      await loginAccount({ email: "demo@infera.ai", password: "InferaDemo1" });
      navigate("/overview");
    } catch (err) {
      setSubmitError(err?.message || "Demo operator verification failed — confirm backend service is reachable.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className={styles.layout}>
      <div className={styles.artColumn}>
        <div className={styles.artHead}>
          <span className={styles.challengeTag}>{CHALLENGE_LABEL}</span>
          <h2>One core. Changing evidence.</h2>
          <p>Inspect how multimodal intelligence responds when signals degrade, disappear, and return.</p>
        </div>
        <div className={styles.constellationBox}>
          <SensorConstellation sensors={DEMO_SENSORS} interactive={false} showLegend={false} />
        </div>
        <p className={styles.quote}>{PRODUCT_TAGLINE}</p>
      </div>

      <div className={`${styles.panelColumn} sf-animate-enter`}>
        <div className={styles.panelTopBar}>
          <Link to="/" className={styles.brandLink} aria-label="Back to INFERA platform overview">
            <ProductBrand />
          </Link>
          <ThemeToggle />
        </div>

        <div className={styles.headingBlock}>
          <span className="sf-eyebrow">Operator &amp; Safety Audit Access</span>
          <h1 className={styles.title}>Sign in to INFERA.</h1>
          <p className={styles.hint}>
            Create an operator session to record stress tests, promote or roll back model checkpoints, and export
            signed audit trails—or enter the live console directly as a guest.
          </p>
        </div>

        {sessionNotice && !currentUser ? (
          <div className={styles.signedBanner} role="status">
            <div>{sessionNotice}</div>
            <button type="button" className="sf-btn-ghost" onClick={clearSessionNotice}>
              Dismiss
            </button>
          </div>
        ) : null}

        {currentUser ? (
          <div className={styles.signedBanner} role="status">
            <div>
              Signed in as <strong>{currentUser.full_name}</strong> ({currentUser.email} · {currentUser.role})
            </div>
            <div className={styles.signedActions}>
              <Link to="/overview" className="sf-btn-primary">
                Open Console
              </Link>
              <button
                type="button"
                className="sf-btn-ghost"
                onClick={async () => {
                  await logoutAccount();
                  setStatusNote("Signed out cleanly.");
                }}
              >
                Sign Out
              </button>
            </div>
          </div>
        ) : null}

        <div className={styles.tabRow} role="tablist" aria-label="Authentication mode">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "signin"}
            className={styles.tabBtn}
            onClick={() => switchMode("signin")}
          >
            Sign In
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "signup"}
            className={styles.tabBtn}
            onClick={() => switchMode("signup")}
          >
            Create Account
          </button>
        </div>

        {submitError ? (
          <div className={styles.errorBanner} role="alert">
            <AlertTriangle size={15} aria-hidden="true" />
            <span>{submitError}</span>
          </div>
        ) : null}

        {statusNote ? <div className={styles.statusBanner}>{statusNote}</div> : null}

        <form className={styles.form} noValidate onSubmit={handleSubmit}>
          {mode === "signup" ? (
            <>
              <label className={styles.field}>
                <span>Full Name</span>
                <div className={styles.inputRow} data-invalid={Boolean(fieldErrors.full_name)}>
                  <User size={16} aria-hidden="true" />
                  <input
                    type="text"
                    name="fullName"
                    autoComplete="name"
                    placeholder="Ada Lovelace"
                    aria-invalid={Boolean(fieldErrors.full_name)}
                    value={form.fullName}
                    onChange={(e) => updateField("fullName", e.target.value, "full_name")}
                  />
                </div>
                {fieldErrors.full_name ? (
                  <span className={styles.fieldError} role="alert">
                    {fieldErrors.full_name}
                  </span>
                ) : null}
              </label>

              <div className={styles.twoColFields}>
                <label className={styles.field}>
                  <span>Organization</span>
                  <div className={styles.inputRow}>
                    <Building2 size={16} aria-hidden="true" />
                    <input
                      type="text"
                      name="organization"
                      autoComplete="organization"
                      placeholder="SenseFusion Lab"
                      value={form.organization}
                      onChange={(e) => updateField("organization", e.target.value, "organization")}
                    />
                  </div>
                </label>

                <label className={styles.field}>
                  <span>Console Role</span>
                  <select
                    name="role"
                    className="sf-select"
                    value={form.role}
                    onChange={(e) => updateField("role", e.target.value, "role")}
                  >
                    <option value="operator">Operator</option>
                    <option value="reviewer">Reviewer</option>
                  </select>
                </label>
              </div>
            </>
          ) : null}

          <label className={styles.field}>
            <span>Operator Email</span>
            <div className={styles.inputRow} data-invalid={Boolean(fieldErrors.email)}>
              <Mail size={16} aria-hidden="true" />
              <input
                type="email"
                name="email"
                autoComplete="email"
                placeholder="operator@infera.ai"
                aria-invalid={Boolean(fieldErrors.email)}
                value={form.email}
                onChange={(e) => updateField("email", e.target.value, "email")}
              />
            </div>
            {fieldErrors.email ? (
              <span className={styles.fieldError} role="alert">
                {fieldErrors.email}
              </span>
            ) : null}
          </label>

          <div className={styles.field}>
            <label htmlFor="auth-password">Password</label>
            <div className={styles.inputRow} data-invalid={Boolean(fieldErrors.password)}>
              <Lock size={16} aria-hidden="true" />
              <input
                id="auth-password"
                type={showPw ? "text" : "password"}
                name="password"
                autoComplete={mode === "signup" ? "new-password" : "current-password"}
                placeholder="••••••••"
                aria-invalid={Boolean(fieldErrors.password)}
                value={form.password}
                onChange={(e) => updateField("password", e.target.value, "password")}
              />
              <button
                type="button"
                className={styles.eyeBtn}
                onClick={() => setShowPw((p) => !p)}
                aria-label={showPw ? "Hide password" : "Show password"}
              >
                {showPw ? <EyeOff size={15} /> : <Eye size={15} />}
              </button>
            </div>
            {fieldErrors.password ? (
              <span className={styles.fieldError} role="alert">
                {fieldErrors.password}
              </span>
            ) : null}
          </div>

          {mode === "signup" ? (
            <>
              <div className={styles.pwChecklist} aria-label="Password strength rules">
                {passwordRules.map((rule) => (
                  <span key={rule.label} className={styles.pwChip} data-met={rule.met ? "true" : "false"}>
                    <Check size={10} aria-hidden="true" />
                    <span>{rule.label}</span>
                  </span>
                ))}
              </div>

              <div className={styles.field}>
                <label htmlFor="auth-confirm-password">Confirm Password</label>
                <div className={styles.inputRow} data-invalid={Boolean(fieldErrors.confirm_password)}>
                  <Lock size={16} aria-hidden="true" />
                  <input
                    id="auth-confirm-password"
                    type={showConfirmPw ? "text" : "password"}
                    name="confirmPassword"
                    autoComplete="new-password"
                    placeholder="••••••••"
                    aria-invalid={Boolean(fieldErrors.confirm_password)}
                    value={form.confirmPassword}
                    onChange={(e) => updateField("confirmPassword", e.target.value, "confirm_password")}
                  />
                  <button
                    type="button"
                    className={styles.eyeBtn}
                    onClick={() => setShowConfirmPw((p) => !p)}
                    aria-label={showConfirmPw ? "Hide confirm password" : "Show confirm password"}
                  >
                    {showConfirmPw ? <EyeOff size={15} /> : <Eye size={15} />}
                  </button>
                </div>
                {fieldErrors.confirm_password ? (
                  <span className={styles.fieldError} role="alert">
                    {fieldErrors.confirm_password}
                  </span>
                ) : null}
              </div>
            </>
          ) : null}

          <button type="submit" className="sf-btn-primary" disabled={submitting}>
            {mode === "signup" ? <UserPlus size={16} aria-hidden="true" /> : <ArrowRight size={16} aria-hidden="true" />}
            <span>
              {submitting
                ? mode === "signup"
                  ? "Creating Account..."
                  : "Verifying..."
                : mode === "signup"
                  ? "Create Operator Account"
                  : "Enter Console"}
            </span>
          </button>
        </form>

        <div className={styles.altRow}>
          <button type="button" className="sf-btn-ghost" onClick={handleDemoLogin} disabled={submitting}>
            <span>Sign in as Demo Operator</span>
          </button>
          <Link to="/overview" className={styles.guestLink}>
            Browse Observatory as Guest →
          </Link>
        </div>

        <p className={styles.demoNote}>
          Operator sessions are revocable and role-scoped. Administrative model promotions and rollbacks require
          runtime authorization verification inside Models &amp; Runtime.
        </p>

        <Link to="/" className={styles.backLink}>
          <ArrowLeft size={14} aria-hidden="true" />
          <span>Back to platform home</span>
        </Link>
      </div>
    </div>
  );
}
