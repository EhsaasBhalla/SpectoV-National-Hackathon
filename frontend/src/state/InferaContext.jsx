import { createContext, useCallback, useContext, useEffect, useState } from "react";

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

const InferaContext = createContext(null);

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

  const [loading, setLoading] = useState(true);
  const [inferring, setInferring] = useState(false);
  const [simulatingRecovery, setSimulatingRecovery] = useState(false);
  const [error, setError] = useState(null);
  const [actionError, setActionError] = useState(null);
  const [adminToken, setAdminTokenState] = useState(() => getAdminToken());
  const [currentUser, setCurrentUser] = useState(null);
  const [authChecked, setAuthChecked] = useState(false);
  const [exploredAbstain, setExploredAbstain] = useState(false);
  const [switchedDrive, setSwitchedDrive] = useState(false);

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

      if (getSessionToken()) {
        try {
          const meRes = await fetchCurrentUser(signal?.addEventListener ? signal : undefined);
          if (!signal?.aborted) setCurrentUser(meRes?.user || null);
        } catch {
          persistSessionToken("");
          if (!signal?.aborted) setCurrentUser(null);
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

  const runRecoverySimulation = useCallback(async (payload = {}) => {
    setSimulatingRecovery(true);
    setActionError(null);
    try {
      const sim = await simulateRecovery({
        faulty_sensor: "rgb",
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
  }, []);

  const runQuickRecoveryProbe = useCallback(() => runRecoverySimulation(), [runRecoverySimulation]);

  const loginAccount = useCallback(async ({ email, password }) => {
    const res = await loginUser({ email, password });
    if (res?.token) persistSessionToken(res.token);
    setCurrentUser(res?.user || null);
    setAuthChecked(true);
    return res;
  }, []);

  const registerAccount = useCallback(async (payload) => {
    const res = await registerUser(payload);
    if (res?.token) persistSessionToken(res.token);
    setCurrentUser(res?.user || null);
    setAuthChecked(true);
    return res;
  }, []);

  const logoutAccount = useCallback(async () => {
    try {
      if (getSessionToken()) {
        await logoutUser();
      }
    } catch {
      // Clear local session cleanly even if backend session already expired
    } finally {
      persistSessionToken("");
      setCurrentUser(null);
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
