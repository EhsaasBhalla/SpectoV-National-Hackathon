/**
 * Pluggable Modality Stream Viewer Registry for INFERA UI.
 * Maps declared backend viewer_type identifiers ("image_2d", "point_cloud_4d",
 * "timeseries_1d", "vector_telemetry") to reusable UI renderers so new sensor
 * modalities or entire domains render without modifying SensorMonitorPage logic.
 */

import { Activity, Camera, Cpu } from "lucide-react";

import { BevPointViewer } from "../components/BevPointViewer/BevPointViewer.jsx";
import { ImuGpsPanel } from "../components/ImuGpsPanel/ImuGpsPanel.jsx";

function _tone(val) {
  return String(val || "unknown").toLowerCase();
}

export function GenericImageStreamCard({
  spec,
  sampleId,
  imageUrl,
  failed,
  onError,
  faultType = "none",
  faultSeverity = 2,
  liveState,
  styles,
}) {
  const hasFault = faultType && faultType !== "none";
  return (
    <article className="sf-card">
      <div className={styles.cardHead}>
        <div>
          <h2 className={styles.cardTitle}>{spec.display_name || spec.sensor_id}</h2>
          <p className={styles.cardNote}>
            <Camera size={11} className={styles.inlineIcon} aria-hidden="true" />{" "}
            {hasFault ? `Injected ${faultType} (severity ${faultSeverity})` : "Synchronized 2D sensor stream"}
          </p>
        </div>
        <span className="sf-badge" data-tone={hasFault ? "degraded" : _tone(liveState)}>
          {hasFault ? `FAULT: ${String(faultType).toUpperCase()}` : liveState || "LOADING"}
        </span>
      </div>
      {imageUrl && !failed ? (
        <img
          className={styles.streamImg}
          src={imageUrl}
          alt={`${spec.display_name || spec.sensor_id} stream for ${sampleId}`}
          onError={onError}
        />
      ) : (
        <div className={styles.emptyMedia}>
          {failed
            ? `${spec.short_label || spec.sensor_id} preview unavailable for this sample.`
            : "Waiting for sample selection..."}
        </div>
      )}
    </article>
  );
}

export function Timeseries1DStreamCard({ spec, data, loading = false, error = null, liveState, styles }) {
  const series = Array.isArray(data?.series) ? data.series : [];
  const channels = Array.isArray(data?.channels) ? data.channels : spec.channels || [];
  const steps = series.length;
  const maxCols = Math.min(3, series[0]?.length || 0);

  let minVal = Infinity;
  let maxVal = -Infinity;
  for (let i = 0; i < steps; i += 1) {
    for (let c = 0; c < maxCols; c += 1) {
      const v = Number(series[i][c]);
      if (Number.isFinite(v)) {
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }
    }
  }
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal) || maxVal - minVal < 1e-4) {
    minVal = -1;
    maxVal = 1;
  }

  const svgW = 280;
  const svgH = 92;
  const pad = 8;
  const palette = ["var(--sf-teal)", "var(--sf-blue)", "var(--sf-brass)"];

  return (
    <article className="sf-card">
      <div className={styles.cardHead}>
        <div>
          <h2 className={styles.cardTitle}>{spec.display_name || spec.sensor_id}</h2>
          <p className={styles.cardNote}>
            <Activity size={11} className={styles.inlineIcon} aria-hidden="true" />{" "}
            1D temporal window ({data?.steps ?? steps} steps · σ={Number(data?.std_mean ?? 0).toFixed(3)})
          </p>
        </div>
        <span className="sf-badge" data-tone={_tone(liveState)}>
          {liveState || "LOADING"}
        </span>
      </div>

      {error ? (
        <div className={styles.emptyMedia}>{error}</div>
      ) : loading ? (
        <div className={styles.emptyMedia}>Loading waveform telemetry...</div>
      ) : steps === 0 ? (
        <div className={styles.emptyMedia}>No timeseries steps returned for this sample.</div>
      ) : (
        <div style={{ display: "grid", gap: "0.5rem" }}>
          <svg
            viewBox={`0 0 ${svgW} ${svgH}`}
            style={{ width: "100%", height: "110px", background: "var(--sf-surface-muted)", borderRadius: "var(--radius-sm)" }}
            role="img"
            aria-label={`${spec.display_name || spec.sensor_id} waveform chart`}
          >
            {Array.from({ length: maxCols }, (_, col) => {
              const pts = series
                .map((row, idx) => {
                  const x = pad + (idx / Math.max(1, steps - 1)) * (svgW - pad * 2);
                  const y = pad + (1 - (Number(row[col] ?? 0) - minVal) / (maxVal - minVal)) * (svgH - pad * 2);
                  return `${x.toFixed(1)},${y.toFixed(1)}`;
                })
                .join(" ");
              return (
                <polyline
                  key={channels[col] || col}
                  fill="none"
                  stroke={palette[col % palette.length]}
                  strokeWidth="1.9"
                  points={pts}
                />
              );
            })}
          </svg>
          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.45rem" }}>
            {channels.slice(0, 6).map((ch, idx) => (
              <span key={ch} className="sf-mono" style={{ fontSize: "0.75rem", color: "var(--sf-ink-soft)" }}>
                {ch}: {steps > 0 ? Number(series[steps - 1][idx] ?? 0).toFixed(2) : "—"}
              </span>
            ))}
          </div>
        </div>
      )}
    </article>
  );
}

export function VectorTelemetryStreamCard({ spec, data, loading = false, error = null, liveState, styles }) {
  const vec = Array.isArray(data?.vector) ? data.vector : [];
  const channels = Array.isArray(data?.channels) ? data.channels : spec.channels || [];

  return (
    <article className="sf-card">
      <div className={styles.cardHead}>
        <div>
          <h2 className={styles.cardTitle}>{spec.display_name || spec.sensor_id}</h2>
          <p className={styles.cardNote}>
            <Cpu size={11} className={styles.inlineIcon} aria-hidden="true" /> Scalar kinematic / telemetry vector
          </p>
        </div>
        <span className="sf-badge" data-tone={_tone(liveState)}>
          {liveState || "LOADING"}
        </span>
      </div>

      {error ? (
        <div className={styles.emptyMedia}>{error}</div>
      ) : loading ? (
        <div className={styles.emptyMedia}>Loading telemetry vector...</div>
      ) : vec.length === 0 ? (
        <div className={styles.emptyMedia}>No scalar telemetry vector returned.</div>
      ) : (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(90px, 1fr))",
            gap: "0.55rem",
          }}
        >
          {vec.map((val, idx) => (
            <div
              key={channels[idx] || idx}
              style={{
                padding: "0.55rem 0.65rem",
                borderRadius: "var(--radius-sm)",
                background: "var(--sf-surface-muted)",
                border: "1px solid var(--sf-line)",
              }}
            >
              <div className="sf-data-label">{channels[idx] || `v${idx}`}</div>
              <strong className="sf-mono" style={{ fontSize: "0.95rem" }}>
                {Number(val).toFixed(3)}
              </strong>
            </div>
          ))}
        </div>
      )}
    </article>
  );
}

export const STREAM_VIEWER_REGISTRY = {
  image_2d: GenericImageStreamCard,
  point_cloud_4d: BevPointViewer,
  point_cloud_bev: BevPointViewer,
  timeseries_1d: Timeseries1DStreamCard,
  vector_telemetry: VectorTelemetryStreamCard,
  scalar_vector: VectorTelemetryStreamCard,
  aux_imu_gps: ImuGpsPanel,
  imu_gps_aux: ImuGpsPanel,
};

export function getStreamViewer(viewerType) {
  return STREAM_VIEWER_REGISTRY[String(viewerType || "vector_telemetry").toLowerCase()] || VectorTelemetryStreamCard;
}
