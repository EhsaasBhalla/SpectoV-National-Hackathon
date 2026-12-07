import { useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import { flushSync } from "react-dom";

import {
  getAdminToken,
  getSessionToken,
  setAdminToken as persistAdminToken,
  setSessionToken as persistSessionToken,
} from "../api/client.js";
import { fetchCurrentUser, loginUser, logoutUser, registerUser } from "../api/auth.js";
import { fetchDatasets, fetchPresets } from "../api/datasets.js";
import { fetchHealth } from "../api/health.js";
import { fetchRunProvenance, fetchRuns, runSampleInference } from "../api/inference.js";
import { fetchModels } from "../api/models.js";
import { simulateRecovery } from "../api/recovery.js";
import { fetchDrives, fetchSamples, fetchSampleSensorStatus } from "../api/samples.js";
import { CMHT_RESOLVED_CONFIG, resolveDomainConfig } from "../domain/domainConfig.js";
import { InferaContext } from "./inferaContextRef.js";

const THEME_STORAGE_KEY = "infera_theme";
const AUTH_HINT_STORAGE_KEY = "infera_auth_hint";

function readInitialTheme() {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
    if (document?.documentElement?.dataset?.theme === "light") return "light";
  } catch {
    // Ignore storage unavailability cleanly
  }
  return "dark";
}

function applyThemeToDom(nextTheme) {
  if (typeof document === "undefined") return;
  const docEl = document.documentElement;
  docEl.dataset.theme = nextTheme;
  docEl.style.colorScheme = nextTheme;
  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, nextTheme);
  } catch {
    // Ignore storage restriction cleanly
  }
}

function setAuthHint(active) {
  try {
    if (active) {
      window.localStorage.setItem(AUTH_HINT_STORAGE_KEY, "1");
    } else {
      window.localStorage.removeItem(AUTH_HINT_STORAGE_KEY);
    }
  } catch {
    // Ignore storage restriction cleanly
  }
}

function hasAuthHint() {
  try {
    return window.localStorage.getItem(AUTH_HINT_STORAGE_KEY) === "1";
  } catch {
    return false;
  }
}

export function InferaProvider({ children }) {
  const [health, setHealth] = useState(null);
  const [datasets, setDatasets] = useState(null);
  const [presets, setPresets] = useState(null);
  const [drives, setDrives] = useState([]);
  const [samples, setSamples] = useState([]);
  const [modelsCatalog, setModelsCatalog] = useState(null);
  const [runs, setRuns] = useState([]);

  const [selectedDriveId, setSelectedDriveId] = useState("");
  const [selectedSampleId, setSelectedSampleId] = useState("");
  const [selectedRunId, setSelectedRunId] = useState("");
  const [sensorStatusData, setSensorStatusData] = useState(null);
  const [latestInference, setLatestInference] = useState(null);
  const [latestProvenance, setLatestProvenance] = useState(null);
  const [latestRecovery, setLatestRecovery] = useState(null);
  const [policyTau, setPolicyTau] = useState(0.92);

  const [loading, setLoading] = useState(true);
  const [inferring, setInferring] = useState(false);
  const [simulatingRecovery, setSimulatingRecovery] = useState(false);
  const [error, setError] = useState(null);
  const [actionError, setActionError] = useState(null);
  const [adminToken, setAdminTokenState] = useState(() => getAdminToken());
  const [currentUser, setCurrentUser] = useState(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [sessionNotice, setSessionNotice] = useState("");
  const [theme, setTheme] = useState(readInitialTheme);
  const [exploredAbstain, setExploredAbstain] = useState(false);
  const [switchedDrive, setSwitchedDrive] = useState(false);
  const hadActiveUserRef = useRef(false);
  const activeThemeTransitionRef = useRef(null);

  useEffect(() => {
    applyThemeToDom(theme);
  }, [theme]);

  useEffect(() => {
    hadActiveUserRef.current = Boolean(currentUser);
  }, [currentUser]);

  const toggleTheme = useCallback(
    async (anchorEl) => {
      const nextTheme = theme === "light" ? "dark" : "light";
      const reducedMotion =
        typeof window !== "undefined" &&
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;

      const commitSync = () => {
        applyThemeToDom(nextTheme);
        try {
          flushSync(() => setTheme(nextTheme));
        } catch {
          setTheme(nextTheme);
        }
      };

      if (
        typeof document === "undefined" ||
        typeof document.startViewTransition !== "function" ||
        reducedMotion
      ) {
        commitSync();
        return;
      }

      if (activeThemeTransitionRef.current) {
        try {
          activeThemeTransitionRef.current.skipTransition?.();
        } catch {
          // ignore if already finished
        }
        activeThemeTransitionRef.current = null;
      }

      const vw = window.innerWidth || document.documentElement?.clientWidth || 1;
      const vh = window.innerHeight || document.documentElement?.clientHeight || 1;
      let x = vw / 2;
      let y = vh / 2;

      const targetEl =
        anchorEl && typeof anchorEl.getBoundingClientRect === "function"
          ? anchorEl
          : document.querySelector('[data-testid="theme-toggle-btn"]');

      if (targetEl && typeof targetEl.getBoundingClientRect === "function") {
        const rect = targetEl.getBoundingClientRect();
        if (rect.width > 0 || rect.height > 0) {
          x = rect.left + rect.width / 2;
          y = rect.top + rect.height / 2;
        }
      }

      const xPct = `${Number(((x / vw) * 100).toFixed(3))}%`;
      const yPct = `${Number(((y / vh) * 100).toFixed(3))}%`;
      const maxCornerDist = Math.hypot(Math.max(x, vw - x), Math.max(y, vh - y)) + 16;
      const cssRefLength = Math.hypot(vw, vh) / Math.SQRT2 || 1;
      const endRadiusPct = `${Math.ceil((maxCornerDist / cssRefLength) * 100)}%`;

      const rootEl = document.documentElement;
      rootEl.style.setProperty("--sf-vt-x", xPct);
      rootEl.style.setProperty("--sf-vt-y", yPct);
      rootEl.style.setProperty("--sf-vt-r", endRadiusPct);

      let transition = null;
      try {
        transition = document.startViewTransition(() => {
          rootEl.classList.add("sf-theme-transitioning");
          commitSync();
          // Force style recalculation while transitions are suppressed so ::view-transition-new(root) captures final theme colors
          void rootEl.offsetHeight;
        });
        activeThemeTransitionRef.current = transition;
        await transition.ready;
        await transition.finished?.catch?.(() => {});
      } catch {
        commitSync();
      } finally {
        if (!transition || activeThemeTransitionRef.current === transition) {
          rootEl.classList.remove("sf-theme-transitioning");
          activeThemeTransitionRef.current = null;
        }
      }
    },
    [theme],
  );

  const selectDrive = useCallback((driveId) => {
    setSelectedDriveId(driveId);
    setSwitchedDrive(true);
  }, []);

  const updateAdminToken = useCallback((nextToken) => {
    persistAdminToken(nextToken);
    setAdminTokenState(getAdminToken());
  }, []);

  const refreshConnection = useCallback(async (signal) => {
    setLoading(true);
    setError(null);
    try {
      const [hResp, dsResp, prResp, drResp, mdlResp, runsResp] = await Promise.all([
        fetchHealth(signal?.addEventListener ? signal : undefined),
        fetchDatasets(signal?.addEventListener ? signal : undefined),
        fetchPresets(signal?.addEventListener ? signal : undefined),
        fetchDrives(signal?.addEventListener ? signal : undefined),
        fetchModels(signal?.addEventListener ? signal : undefined),
        fetchRuns({ limit: 15 }, signal?.addEventListener ? signal : undefined),
      ]);
      if (signal?.aborted) return;
      setHealth(hResp);
      setDatasets(dsResp);
      setPresets(prResp);
      const driveList = drResp?.drives || [];
      setDrives(driveList);
      setModelsCatalog(mdlResp);
      const runList = runsResp?.runs || [];
      setRuns(runList);
      if (runList.length > 0) {
        setSelectedRunId((prev) => (prev && runList.some((r) => r.run_id === prev) ? prev : runList[0].run_id));
      }

      if (getSessionToken() || hasAuthHint() || hadActiveUserRef.current) {
        const hadPrior = Boolean(getSessionToken() || hadActiveUserRef.current);
        try {
          const meRes = await fetchCurrentUser(signal?.addEventListener ? signal : undefined);
          if (!signal?.aborted) {
            if (meRes?.user) {
              setCurrentUser(meRes.user);
              setAuthHint(true);
            } else {
              persistSessionToken("");
              setAuthHint(false);
              setCurrentUser(null);
            }
          }
        } catch (authErr) {
          persistSessionToken("");
          setAuthHint(false);
          if (!signal?.aborted) {
            setCurrentUser(null);
            if (hadPrior) {
              setSessionNotice(
                authErr?.message || "Session expired or signed out because another login occurred.",
              );
            }
          }
        }
      }
      if (!signal?.aborted) setAuthChecked(true);

      if (driveList.length > 0) {
        setSelectedDriveId((prev) =>
          prev && driveList.some((d) => d.drive_id === prev) ? prev : driveList[0].drive_id,
        );
      }
    } catch (err) {
      if (!signal?.aborted) {
        setError(err?.message || "Failed connecting to INFERA Flask backend.");
      }
    } finally {
      if (!signal?.aborted) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    const guard = { aborted: false };
    void refreshConnection(guard);
    return () => {
      guard.aborted = true;
    };
  }, [refreshConnection]);

  useEffect(() => {
    if (!selectedDriveId) return undefined;
    let active = true;
    fetchSamples({ driveId: selectedDriveId, limit: 100 })
      .then((res) => {
        if (!active) return;
        const list = res?.samples || [];
        setSamples(list);
        if (list.length > 0) {
          setSelectedSampleId((prev) =>
            prev && list.some((s) => s.sample_id === prev) ? prev : list[0].sample_id,
          );
        } else {
          setSelectedSampleId("");
        }
      })
      .catch((err) => {
        if (active) {
          setActionError(err?.message || "Unable to load samples for selected drive.");
        }
      });
    return () => {
      active = false;
    };
  }, [selectedDriveId]);

  useEffect(() => {
    if (!selectedSampleId) {
      setSensorStatusData(null);
      return undefined;
    }
    let active = true;
    setSensorStatusData(null);
    fetchSampleSensorStatus(selectedSampleId)
      .then((res) => {
        if (active) setSensorStatusData(res ? { sample_id: selectedSampleId, ...res } : null);
      })
      .catch((err) => {
        if (active) {
          setActionError(err?.message || "Unable to inspect sample sensor status.");
        }
      });
    return () => {
      active = false;
    };
  }, [selectedSampleId]);

  const executeInference = useCallback(
    async (payload = {}) => {
      if (!selectedSampleId) return null;
      setInferring(true);
      setActionError(null);
      try {
        const res = await runSampleInference(selectedSampleId, payload);
        setLatestInference(res);
        if (res?.run_id) setSelectedRunId(res.run_id);
        const [prov, runsRes] = await Promise.all([
          res?.run_id ? fetchRunProvenance(res.run_id) : Promise.resolve(null),
          fetchRuns({ limit: 15 }),
        ]);
        if (prov) setLatestProvenance(prov);
        if (runsRes?.runs) setRuns(runsRes.runs);
        if (res?.decision === "ABSTAIN") setExploredAbstain(true);
        return res;
      } catch (err) {
        setActionError(err?.message || "Inference execution failed.");
        return null;
      } finally {
        setInferring(false);
      }
    },
    [selectedSampleId],
  );

  const domainConfig = useMemo(
    () => resolveDomainConfig(datasets, presets, health),
    [datasets, presets, health],
  );

  const runRecoverySimulation = useCallback(async (payload = {}) => {
    setSimulatingRecovery(true);
    setActionError(null);
    try {
      const sim = await simulateRecovery({
        faulty_sensor: domainConfig.sensorOrder[0] || "rgb",
        fault_mode: "MISSING",
        outage_start: 1,
        outage_end: 3,
        ...payload,
      });
      setLatestRecovery(sim);
      return sim;
    } catch (err) {
      setActionError(err?.message || "Recovery simulation failed.");
      return null;
    } finally {
      setSimulatingRecovery(false);
    }
  }, [domainConfig.sensorOrder]);

  const runQuickRecoveryProbe = useCallback(() => runRecoverySimulation(), [runRecoverySimulation]);

  useEffect(() => {
    if (!currentUser) return undefined;
    let active = true;
    const validateActiveSession = async () => {
      if (!active) return;
      try {
        const meRes = await fetchCurrentUser();
        if (!active) return;
        if (!meRes?.user) {
          persistSessionToken("");
          setAuthHint(false);
          setCurrentUser(null);
        }
      } catch (err) {
        if (!active) return;
        if (err?.status === 401) {
          persistSessionToken("");
          setAuthHint(false);
          setCurrentUser(null);
          setSessionNotice(
            err?.message || "Session expired or signed out because this account logged in elsewhere.",
          );
        }
      }
    };

    const onFocus = () => void validateActiveSession();
    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        void validateActiveSession();
      }
    };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onVisibility);
    const intervalId = window.setInterval(() => void validateActiveSession(), 25000);
    return () => {
      active = false;
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVisibility);
      window.clearInterval(intervalId);
    };
  }, [currentUser]);

  const loginAccount = useCallback(async ({ email, password }) => {
    const res = await loginUser({ email, password });
    if (res?.token) persistSessionToken(res.token);
    setAuthHint(Boolean(res?.user));
    setCurrentUser(res?.user || null);
    setSessionNotice(
      res?.previous_session_logged_out && !res?.user?.is_demo
        ? "Signed in on this browser — prior operator session logged out."
        : "",
    );
    setAuthChecked(true);
    return res;
  }, []);

  const registerAccount = useCallback(async (payload) => {
    const res = await registerUser(payload);
    if (res?.token) persistSessionToken(res.token);
    setAuthHint(Boolean(res?.user));
    setCurrentUser(res?.user || null);
    setSessionNotice(
      res?.previous_session_logged_out && !res?.user?.is_demo
        ? "Signed in on this browser — prior operator session logged out."
        : "",
    );
    setAuthChecked(true);
    return res;
  }, []);

  const logoutAccount = useCallback(async () => {
    try {
      await logoutUser();
    } catch {
      // Clear local session cleanly even if backend session already expired
    } finally {
      persistSessionToken("");
      setAuthHint(false);
      setCurrentUser(null);
      setSessionNotice("");
    }
  }, []);

  const missions = [
    { id: "inspect", label: "Inspect live stream audit", done: Boolean(sensorStatusData), xp: 20 },
    { id: "estimate", label: "Run calibrated inference", done: Boolean(latestInference || runs.length > 0), xp: 30 },
    {
      id: "abstain",
      label: "Verify zero-evidence abstain",
      done: exploredAbstain || runs.some((r) => r.decision === "ABSTAIN"),
      xp: 30,
    },
    { id: "recovery", label: "Probe recovery clip", done: Boolean(latestRecovery), xp: 25 },
    { id: "drive", label: "Switch replay drive context", done: switchedDrive, xp: 15 },
  ];

  const value = {
    health,
    datasets,
    presets,
    domainConfig,
    drives,
    samples,
    modelsCatalog,
    runs,
    missions,
    selectedDriveId,
    setSelectedDriveId: selectDrive,
    selectedSampleId,
    setSelectedSampleId,
    selectedRunId,
    setSelectedRunId,
    sensorStatusData,
    latestInference,
    latestProvenance,
    latestRecovery,
    policyTau,
    setPolicyTau,
    loading,
    inferring,
    simulatingRecovery,
    error,
    actionError,
    connected: Boolean(health?.api_ready),
    adminToken,
    setAdminToken: updateAdminToken,
    currentUser,
    authChecked,
    sessionNotice,
    clearSessionNotice: () => setSessionNotice(""),
    theme,
    toggleTheme,
    loginAccount,
    registerAccount,
    logoutAccount,
    refreshConnection,
    executeInference,
    runRecoverySimulation,
    runQuickRecoveryProbe,
  };

  return <InferaContext.Provider value={value}>{children}</InferaContext.Provider>;
}

export function useInfera() {
  const ctx = useContext(InferaContext);
  if (!ctx) {
    throw new Error("useInfera must be used inside <InferaProvider>.");
  }
  return ctx;
}

export function useDomainConfig() {
  const ctx = useContext(InferaContext);
  return ctx?.domainConfig || CMHT_RESOLVED_CONFIG;
}
