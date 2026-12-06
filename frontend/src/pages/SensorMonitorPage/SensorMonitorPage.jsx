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
import { GenericImageStreamCard, getStreamViewer } from "../../domain/streamViewerRegistry.jsx";
import { useInfera } from "../../state/InferaContext.jsx";
import styles from "./SensorMonitorPage.module.css";

function _tone(val) {
  return String(val || "unknown").toLowerCase();
}

function _formatFaultLabel(val) {
  return String(val || "")
    .split(/[_\s]+/)
    .filter(Boolean)
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

export function SensorMonitorPage() {
  const {
    health,
    presets,
    domainConfig,
    samples,
    selectedDriveId,
    selectedSampleId,
    setSelectedSampleId,
    sensorStatusData,
    latestInference,
    inferring,
    error,
    actionError,
    executeInference,
  } = useInfera();

  const sensorIds = domainConfig.sensorOrder;
  const imageSpecs = domainConfig.sensors.filter((s) => s.viewer_type === "image_2d");
  const pcSpecs = domainConfig.sensors.filter(
    (s) => s.viewer_type === "point_cloud_4d" || s.viewer_type === "point_cloud_bev",
  );
  const dynamicNonImgSpecs = domainConfig.sensors.filter((s) => s.viewer_type !== "image_2d");

  const [sampleDetail, setSampleDetail] = useState(null);
  const [lidarPreview, setLidarPreview] = useState(null);
  const [radarPreview, setRadarPreview] = useState(null);
  const [auxPreview, setAuxPreview] = useState(null);
  const [genericPreviews, setGenericPreviews] = useState({});
  const [loadingStreams, setLoadingStreams] = useState(false);
  const [streamError, setStreamError] = useState(null);
  const [faultType, setFaultType] = useState("none");
  const [thermalFaultType, setThermalFaultType] = useState("none");
  const [customFaults, setCustomFaults] = useState({});
  const [faultSeverity, setFaultSeverity] = useState(2);
  const [rgbFailed, setRgbFailed] = useState(false);
  const [thermalFailed, setThermalFailed] = useState(false);
  const [imgFailedMap, setImgFailedMap] = useState({});
  const [playingDrive, setPlayingDrive] = useState(false);

  useEffect(() => {
    setPlayingDrive(false);
  }, [selectedDriveId]);

  useEffect(() => {
    setImgFailedMap({});
  }, [selectedSampleId, customFaults, faultSeverity]);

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
      setGenericPreviews({});
      return undefined;
    }

    let active = true;
    setLoadingStreams(true);
    setStreamError(null);

    if (domainConfig.isDefaultCmht) {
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
    } else {
      const nonImg = domainConfig.sensors.filter((s) => s.viewer_type !== "image_2d");
      Promise.all([
        fetchSampleDetail(selectedSampleId),
        ...nonImg.map((sp) =>
          fetchSamplePreviewJson(
            selectedSampleId,
            sp.sensor_id,
            sp.viewer_type === "point_cloud_4d" ? { maxPoints: 1024 } : {},
          ).catch(() => null),
        ),
      ])
        .then(([detail, ...rest]) => {
          if (!active) return;
          setSampleDetail(detail);
          const nextMap = {};
          nonImg.forEach((sp, idx) => {
            if (rest[idx] != null) nextMap[sp.sensor_id] = rest[idx];
          });
          setGenericPreviews(nextMap);
        })
        .catch((err) => {
          if (!active || err?.name === "AbortError") return;
          setStreamError(err?.message || "Failed to load multimodal preview streams");
        })
        .finally(() => {
          if (active) setLoadingStreams(false);
        });
    }

    return () => {
      active = false;
    };
  }, [selectedSampleId, domainConfig.isDefaultCmht, domainConfig.domainId]);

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
  const activeSensorMap =
    (latestInference?.sample_id === selectedSampleId ? latestInference.sensor_status : null) ||
    (sensorStatusData?.sample_id === selectedSampleId ? sensorStatusData.sensor_status : null) ||
    {};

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

  const seqLabel = domainConfig.terminology.sequence_label || "Drive";
  const frameLabel = domainConfig.terminology.sample_label || "Frame";

  return (
    <div className={`${styles.root} sf-animate-enter`}>
      <div className={styles.header}>
        <div>
          <span className="sf-eyebrow">
            {domainConfig.isDefaultCmht
              ? "6-Stream Synchronized Frame Telemetry"
              : `${sensorIds.length}-Stream Synchronized ${frameLabel} Telemetry`}
          </span>
          <h1 className={styles.title}>Sensor Monitor &amp; Geometry Inspector</h1>
          <p className={styles.subtitle}>
            {domainConfig.isDefaultCmht
              ? "Inspect synchronized RGB camera, Thermal IR, metric LiDAR + mmWave Radar BEV scatter geometry, IMU waveforms, and GPS motion vectors per held-out shard frame."
              : `Inspect synchronized ${domainConfig.sensors.map((s) => s.short_label).join(", ")} streams per held-out shard ${frameLabel.toLowerCase()}.`}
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
            <span>Previous {frameLabel}</span>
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
            <span>{playingDrive ? `Pause ${seqLabel}` : `Play ${seqLabel}`}</span>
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
            <span>Next {frameLabel}</span>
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

      {domainConfig.isDefaultCmht ? (
        <>
          {/* Preview Fault Controls (Active Drive/Frame switched cleanly in global header) */}
          <section className={styles.controlsBar} aria-label="Stream preview corruption controls">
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
                    {_formatFaultLabel(preset)}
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
                    {_formatFaultLabel(preset)}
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
                    {faultType === "none" ? "Synchronized sensor frame" : `Injected ${faultType} (severity ${faultSeverity})`}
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
        </>
      ) : (
        <>
          {imageSpecs.length > 0 ? (
            <section className={styles.controlsBar} aria-label="Stream preview corruption controls">
              {imageSpecs.map((sp) => (
                <div key={`ctrl-${sp.sensor_id}`} className={styles.controlField}>
                  <label className="sf-data-label" htmlFor={`monitor-fault-${sp.sensor_id}`}>
                    {sp.short_label} Fault Preview
                  </label>
                  <select
                    id={`monitor-fault-${sp.sensor_id}`}
                    className="sf-select"
                    value={customFaults[sp.sensor_id] || "none"}
                    onChange={(e) => setCustomFaults((p) => ({ ...p, [sp.sensor_id]: e.target.value }))}
                  >
                    <option value="none">Clean {sp.short_label}</option>
                    {(presets?.corruption_presets?.[sp.sensor_id] || sp.corruption_presets || []).map((preset) => (
                      <option key={preset} value={preset}>
                        {preset}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
              <div className={styles.controlFieldSmall}>
                <label className="sf-data-label" htmlFor="monitor-severity-select">
                  Severity
                </label>
                <select
                  id="monitor-severity-select"
                  className="sf-select"
                  value={faultSeverity}
                  onChange={(e) => setFaultSeverity(Number(e.target.value))}
                >
                  <option value={1}>Sev 1</option>
                  <option value={2}>Sev 2</option>
                  <option value={3}>Sev 3</option>
                </select>
              </div>
            </section>
          ) : null}

          {imageSpecs.length > 0 ? (
            <section className={styles.twoColGrid} aria-label="2D image stream previews">
              {imageSpecs.map((sp) => {
                const ctype = customFaults[sp.sensor_id] || "none";
                const opts = ctype !== "none" ? { corruptionType: ctype, severity: faultSeverity } : {};
                const imgUrl = selectedSampleId ? getSamplePreviewUrl(selectedSampleId, sp.sensor_id, opts) : "";
                return (
                  <GenericImageStreamCard
                    key={`img-${sp.sensor_id}`}
                    spec={sp}
                    sampleId={selectedSampleId}
                    imageUrl={imgUrl}
                    failed={Boolean(imgFailedMap[sp.sensor_id])}
                    onError={() => setImgFailedMap((p) => ({ ...p, [sp.sensor_id]: true }))}
                    faultType={ctype}
                    faultSeverity={faultSeverity}
                    liveState={activeSensorMap[sp.sensor_id]?.state}
                    styles={styles}
                  />
                );
              })}
            </section>
          ) : null}

          {pcSpecs.length > 0 ? (
            <section className={styles.twoColGrid} aria-label="Spatial point cloud BEV projection">
              <article className="sf-card">
                <div className={styles.cardHead}>
                  <div>
                    <h2 className={styles.cardTitle}>
                      {pcSpecs.map((s) => s.short_label).join(" & ")} BEV Projection
                    </h2>
                    <p className={styles.cardNote}>Top-down 3D point cloud occupancy view</p>
                  </div>
                </div>
                <BevPointViewer
                  lidarData={genericPreviews[pcSpecs[0].sensor_id]}
                  radarData={pcSpecs[1] ? genericPreviews[pcSpecs[1].sensor_id] : null}
                  primaryLabel={pcSpecs[0].short_label}
                  secondaryLabel={pcSpecs[1]?.short_label || "Aux"}
                  loading={loadingStreams}
                  error={streamError}
                />
              </article>
            </section>
          ) : null}

          {dynamicNonImgSpecs.filter((s) => s.viewer_type !== "point_cloud_4d").length > 0 ? (
            <section className={styles.twoColGrid} aria-label="Timeseries and scalar telemetry streams">
              {dynamicNonImgSpecs
                .filter((s) => s.viewer_type !== "point_cloud_4d")
                .map((sp) => {
                  const Viewer = getStreamViewer(sp.viewer_type);
                  return (
                    <Viewer
                      key={`dyn-${sp.sensor_id}`}
                      spec={sp}
                      data={genericPreviews[sp.sensor_id]}
                      loading={loadingStreams}
                      error={streamError}
                      liveState={activeSensorMap[sp.sensor_id]?.state}
                      styles={styles}
                    />
                  );
                })}
            </section>
          ) : null}
        </>
      )}

      {/* Timestamp Synchrony Matrix & Frame Contract */}
      <article className="sf-card">
        <div className={styles.cardHead}>
          <div>
            <h2 className={styles.cardTitle}>
              {domainConfig.isDefaultCmht
                ? "6-Stream Synchrony Audit & Frame Contract"
                : `${sensorIds.length}-Stream Synchrony Audit & ${frameLabel} Contract`}
            </h2>
            <p className={styles.cardNote}>
              {sampleDetail
                ? `Split: ${sampleDetail.split || "held-out"} · Available streams: ${domainConfig.formatStreams(sampleDetail.available_streams)}`
                : "Timestamp offsets measured against anchor budget"}
            </p>
          </div>
        </div>

        <div className={styles.syncTable}>
          {sensorIds.map((sid) => (
            <TimestampHealthRow key={sid} sensorId={sid} status={activeSensorMap[sid]} />
          ))}
        </div>
      </article>
    </div>
  );
}
