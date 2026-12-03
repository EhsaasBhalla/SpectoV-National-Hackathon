import { useEffect, useState } from "react";
import { AlertTriangle, ChevronLeft, ChevronRight, Eye, Pause, Play } from "lucide-react";

import {
  fetchSampleDetail,
  fetchSamplePreviewJson,
  getSamplePreviewUrl,
} from "../../api/samples.js";
import { BevPointViewer } from "../../components/BevPointViewer/BevPointViewer.jsx";
import { ImuGpsPanel } from "../../components/ImuGpsPanel/ImuGpsPanel.jsx";
import { TimestampHealthRow } from "../../components/TimestampHealthRow/TimestampHealthRow.jsx";
import { useInfera } from "../../state/InferaContext.jsx";
import { SENSOR_IDS } from "../../utils/sensorState.js";
import styles from "./SensorMonitorPage.module.css";

function _tone(val) {
  return String(val || "unknown").toLowerCase();
}

export function SensorMonitorPage() {
  const {
    health,
    presets,
    drives,
    samples,
    selectedDriveId,
    setSelectedDriveId,
    selectedSampleId,
    setSelectedSampleId,
    sensorStatusData,
    latestInference,
    inferring,
    error,
    actionError,
    executeInference,
  } = useInfera();

  const [sampleDetail, setSampleDetail] = useState(null);
  const [lidarPreview, setLidarPreview] = useState(null);
  const [radarPreview, setRadarPreview] = useState(null);
  const [auxPreview, setAuxPreview] = useState(null);
  const [loadingStreams, setLoadingStreams] = useState(false);
  const [streamError, setStreamError] = useState(null);
  const [faultType, setFaultType] = useState("none");
  const [thermalFaultType, setThermalFaultType] = useState("none");
  const [faultSeverity, setFaultSeverity] = useState(2);
  const [rgbFailed, setRgbFailed] = useState(false);
  const [thermalFailed, setThermalFailed] = useState(false);
  const [playingDrive, setPlayingDrive] = useState(false);

  useEffect(() => {
    setPlayingDrive(false);
  }, [selectedDriveId]);

  useEffect(() => {
    if (!playingDrive || samples.length <= 1) return undefined;
    const timer = window.setInterval(() => {
      const idx = samples.findIndex((s) => s.sample_id === selectedSampleId);
      if (idx < 0 || idx + 1 >= samples.length) {
        setPlayingDrive(false);
        return;
      }
      setSelectedSampleId(samples[idx + 1].sample_id);
    }, 950);
    return () => window.clearInterval(timer);
  }, [playingDrive, samples, selectedSampleId, setSelectedSampleId]);

  useEffect(() => {
    if (!selectedSampleId) {
      setSampleDetail(null);
      setLidarPreview(null);
      setRadarPreview(null);
      setAuxPreview(null);
      return undefined;
    }

    let active = true;
    setLoadingStreams(true);
    setStreamError(null);

    Promise.all([
      fetchSampleDetail(selectedSampleId),
      fetchSamplePreviewJson(selectedSampleId, "lidar", { maxPoints: 1024 }),
      fetchSamplePreviewJson(selectedSampleId, "radar_cmht", { maxPoints: 512 }),
      fetchSamplePreviewJson(selectedSampleId, "imu", {}),
    ])
      .then(([detail, lidar, radar, aux]) => {
        if (!active) return;
        setSampleDetail(detail);
        setLidarPreview(lidar);
        setRadarPreview(radar);
        setAuxPreview(aux);
      })
      .catch((err) => {
        if (!active || err?.name === "AbortError") return;
        setStreamError(err?.message || "Failed to load multimodal preview streams");
      })
      .finally(() => {
        if (active) setLoadingStreams(false);
      });

    return () => {
      active = false;
    };
  }, [selectedSampleId]);

  const rgbFaultPresets = presets?.corruption_presets?.rgb || [
    "blur",
    "noise",
    "exposure",
    "occlusion",
  ];
  const thermalFaultPresets = presets?.corruption_presets?.thermal || [
    "contrast_loss",
    "saturation",
    "noise",
  ];
  const activeSensorMap = latestInference?.sensor_status || sensorStatusData?.sensor_status || {};

  const applyRgbFault = faultType !== "none" ? { corruptionType: faultType, severity: faultSeverity } : {};
  const applyThermalFault =
    thermalFaultType !== "none" ? { corruptionType: thermalFaultType, severity: faultSeverity } : {};

  const rgbUrl = selectedSampleId ? getSamplePreviewUrl(selectedSampleId, "rgb", applyRgbFault) : "";
  const thermalUrl = selectedSampleId ? getSamplePreviewUrl(selectedSampleId, "thermal", applyThermalFault) : "";

  useEffect(() => {
    setRgbFailed(false);
  }, [rgbUrl]);

  useEffect(() => {
    setThermalFailed(false);
  }, [thermalUrl]);

  const prevId = sampleDetail?.previous_sample_id || null;
  const nextId = sampleDetail?.next_sample_id || null;

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">6-Stream Synchronized Frame Telemetry</span>
          <h1 className={styles.title}>Sensor Monitor &amp; Geometry Inspector</h1>
          <p className={styles.subtitle}>
            Inspect synchronized RGB camera, Thermal IR, metric LiDAR + mmWave Radar BEV scatter geometry, IMU
            waveforms, and GPS motion vectors per held-out shard frame.
          </p>
        </div>

        <div className={styles.headerActions}>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() => {
              setPlayingDrive(false);
              if (prevId) setSelectedSampleId(prevId);
            }}
            disabled={!prevId || loadingStreams}
          >
            <ChevronLeft size={15} aria-hidden="true" />
            <span>Previous Frame</span>
          </button>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() => {
              if (!playingDrive) {
                const idx = samples.findIndex((s) => s.sample_id === selectedSampleId);
                if (idx >= samples.length - 1 && samples.length > 0) {
                  setSelectedSampleId(samples[0].sample_id);
                }
              }
              setPlayingDrive((p) => !p);
            }}
            disabled={samples.length <= 1}
          >
            {playingDrive ? <Pause size={15} aria-hidden="true" /> : <Play size={15} aria-hidden="true" />}
            <span>{playingDrive ? "Pause Drive" : "Play Drive"}</span>
          </button>
          <button
            type="button"
            className="sf-btn-ghost"
            onClick={() => {
              setPlayingDrive(false);
              if (nextId) setSelectedSampleId(nextId);
            }}
            disabled={!nextId || loadingStreams}
          >
            <span>Next Frame</span>
            <ChevronRight size={15} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="sf-btn-primary"
            onClick={() => void executeInference({ mode: "accuracy_first" })}
            disabled={!selectedSampleId || inferring || !health?.model_ready}
          >
            <Play size={15} aria-hidden="true" />
            <span>{inferring ? "Running..." : "Run Live Inference"}</span>
          </button>
        </div>
      </div>

      {(error || actionError || streamError) && (
        <div className={styles.errorBanner} role="alert">
          <AlertTriangle size={16} aria-hidden="true" />
          <span>{error || actionError || streamError}</span>
        </div>
      )}

      {/* Frame & Preview Corruption Controls */}
      <section className={styles.controlsBar} aria-label="Sample and stream preview controls">
        <div className={styles.controlField}>
          <label className="sf-data-label" htmlFor="monitor-drive-select">
            Held-out Drive
          </label>
          <select
            id="monitor-drive-select"
            className="sf-select"
            value={selectedDriveId}
            onChange={(e) => setSelectedDriveId(e.target.value)}
          >
            {drives.length === 0 && <option value="">No drives loaded</option>}
            {drives.map((d) => (
              <option key={d.drive_id} value={d.drive_id}>
                {d.drive_id} ({d.sample_count} samples)
              </option>
            ))}
          </select>
        </div>

        <div className={styles.controlField}>
          <label className="sf-data-label" htmlFor="monitor-sample-select">
            Frame Sample
          </label>
          <select
            id="monitor-sample-select"
            className="sf-select"
            value={selectedSampleId}
            onChange={(e) => setSelectedSampleId(e.target.value)}
          >
            {samples.length === 0 && <option value="">No samples available</option>}
            {samples.map((s) => (
              <option key={s.sample_id} value={s.sample_id}>
                {s.sample_id}
              </option>
            ))}
          </select>
        </div>

        <div className={styles.controlField}>
          <label className="sf-data-label" htmlFor="monitor-fault-select">
            RGB Fault Preview
          </label>
          <select
            id="monitor-fault-select"
            className="sf-select"
            value={faultType}
            onChange={(e) => setFaultType(e.target.value)}
          >
            <option value="none">Clean RGB</option>
            {rgbFaultPresets.map((preset) => (
              <option key={preset} value={preset}>
                {preset}
              </option>
            ))}
          </select>
        </div>

        <div className={styles.controlField}>
          <label className="sf-data-label" htmlFor="monitor-thermal-fault-select">
            Thermal Fault Preview
          </label>
          <select
            id="monitor-thermal-fault-select"
            className="sf-select"
            value={thermalFaultType}
            onChange={(e) => setThermalFaultType(e.target.value)}
          >
            <option value="none">Clean Thermal</option>
            {thermalFaultPresets.map((preset) => (
              <option key={preset} value={preset}>
                {preset}
              </option>
            ))}
          </select>
        </div>

        <div className={styles.controlFieldSmall}>
          <label className="sf-data-label" htmlFor="monitor-severity-select">
            Severity
          </label>
          <select
            id="monitor-severity-select"
            className="sf-select"
            value={faultSeverity}
            disabled={faultType === "none" && thermalFaultType === "none"}
            onChange={(e) => setFaultSeverity(Number(e.target.value))}
          >
            <option value={1}>Sev 1</option>
            <option value={2}>Sev 2</option>
            <option value={3}>Sev 3</option>
          </select>
        </div>
      </section>

      {/* RGB + Thermal Cameras */}
      <section className={styles.twoColGrid} aria-label="Camera and thermal stream previews">
        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>RGB Optical Camera</h2>
              <p className={styles.cardNote}>
                <Eye size={11} className={styles.inlineIcon} aria-hidden="true" />{" "}
                {faultType === "none" ? "Raw shard frame" : `Injected ${faultType} (severity ${faultSeverity})`}
              </p>
            </div>
            <span className="sf-badge" data-tone={faultType !== "none" ? "degraded" : _tone(activeSensorMap.rgb?.state)}>
              {faultType !== "none" ? `FAULT: ${faultType.toUpperCase()}` : activeSensorMap.rgb?.state || "LOADING"}
            </span>
          </div>
          {rgbUrl && !rgbFailed ? (
            <img
              className={styles.streamImg}
              src={rgbUrl}
              alt={`RGB camera frame for ${selectedSampleId}`}
              onError={() => setRgbFailed(true)}
            />
          ) : (
            <div className={styles.emptyMedia}>
              {rgbFailed ? "RGB preview unavailable for this sample." : "Waiting for sample selection..."}
            </div>
          )}
        </article>

        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>Thermal IR Radiometry</h2>
              <p className={styles.cardNote}>
                {applyThermalFault.corruptionType
                  ? `Injected ${applyThermalFault.corruptionType} (severity ${faultSeverity})`
                  : "Pseudo-color long-wave infrared view"}
              </p>
            </div>
            <span
              className="sf-badge"
              data-tone={applyThermalFault.corruptionType ? "degraded" : _tone(activeSensorMap.thermal?.state)}
            >
              {applyThermalFault.corruptionType
                ? `FAULT: ${applyThermalFault.corruptionType.toUpperCase()}`
                : activeSensorMap.thermal?.state || "LOADING"}
            </span>
          </div>
          {thermalUrl && !thermalFailed ? (
            <img
              className={styles.streamImg}
              src={thermalUrl}
              alt={`Thermal IR frame for ${selectedSampleId}`}
              onError={() => setThermalFailed(true)}
            />
          ) : (
            <div className={styles.emptyMedia}>
              {thermalFailed ? "Thermal IR preview unavailable for this sample." : "Waiting for sample selection..."}
            </div>
          )}
        </article>
      </section>

      {/* LiDAR + mmWave Radar BEV & IMU/GPS */}
      <section className={styles.twoColGrid} aria-label="3D BEV geometry and inertial telemetry">
        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>LiDAR &amp; mmWave Radar BEV Projection</h2>
              <p className={styles.cardNote}>Metric 100m × 100m top-down frame centered on ego vehicle</p>
            </div>
          </div>
          <BevPointViewer
            lidarData={lidarPreview}
            radarData={radarPreview}
            loading={loadingStreams}
            error={streamError}
          />
        </article>

        <article className="sf-card">
          <div className={styles.cardHead}>
            <div>
              <h2 className={styles.cardTitle}>IMU 6-Axis &amp; GPS Telemetry</h2>
              <p className={styles.cardNote}>Chronological accelerometer/gyroscope window and GNSS velocity vector</p>
            </div>
          </div>
          <ImuGpsPanel auxData={auxPreview} loading={loadingStreams} error={streamError} />
        </article>
      </section>

      {/* Timestamp Synchrony Matrix & Developer Metadata Drawer */}
      <article className="sf-card">
        <div className={styles.cardHead}>
          <div>
            <h2 className={styles.cardTitle}>6-Stream Synchrony Audit &amp; Frame Contract</h2>
            <p className={styles.cardNote}>
              {sampleDetail
                ? `Split: ${sampleDetail.split || "held-out"} · Available streams: ${(sampleDetail.available_streams || []).join(", ") || "none"}`
                : "Timestamp offsets measured against 150 ms anchor budget"}
            </p>
          </div>
        </div>

        <div className={styles.syncTable}>
          {SENSOR_IDS.map((sid) => (
            <TimestampHealthRow key={sid} sensorId={sid} status={activeSensorMap[sid]} />
          ))}
        </div>

        {sampleDetail ? (
          <details className={styles.devDrawer}>
            <summary className={styles.devSummary}>Frame Ground Truth &amp; Sync Metadata (Developer JSON)</summary>
            <pre className={styles.devPre}>{JSON.stringify(sampleDetail, null, 2)}</pre>
          </details>
        ) : null}
      </article>
    </div>
  );
}
