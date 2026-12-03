import { Move3d, Satellite } from "lucide-react";

import styles from "./ImuGpsPanel.module.css";

function _polylinePoints(series, colIdx) {
  if (!Array.isArray(series) || series.length === 0) return "";
  const vals = series.map((r) => Number(r[colIdx] ?? 0));
  const min = Math.min(...vals);
  const max = Math.max(...vals);
  const span = max - min;
  const n = Math.max(1, vals.length - 1);

  return vals
    .map((v, i) => {
      const x = (i / n) * 120;
      const normY = span < 1e-6 ? 0.5 : (v - min) / span;
      const y = 30 - normY * 24 - 3;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
}

export function ImuGpsPanel({ auxData, loading = false, error = null }) {
  const imu = auxData?.imu;
  const gps = auxData?.gps;
  const channels = imu?.channels || ["ax", "ay", "az", "gx", "gy", "gz"];
  const series = Array.isArray(imu?.series) ? imu.series : [];
  const gpsVec = Array.isArray(gps?.vector) ? gps.vector : [];

  const headingRad = Number(gpsVec[3] ?? 0);
  const headingDeg = Math.round((headingRad * 180) / Math.PI);

  if (error) {
    return <div className={styles.empty}>{error}</div>;
  }

  return (
    <div className={styles.wrap}>
      <div className={styles.sectionBox}>
        <div className={styles.boxHead}>
          <span className={styles.headTitle}>
            <Move3d size={14} className={styles.imuIcon} aria-hidden="true" />
            <span>IMU 6-Axis Window ({imu?.steps ?? 0} steps)</span>
          </span>
          <span className={styles.metaText}>
            Accel std mean: <strong>{imu?.accel_std_mean ?? "—"}</strong>
          </span>
        </div>

        {loading && series.length === 0 ? (
          <div className={styles.empty}>Loading IMU sequence...</div>
        ) : series.length === 0 ? (
          <div className={styles.empty}>No IMU samples available for current frame.</div>
        ) : (
          <div className={styles.sparkGrid}>
            {channels.map((ch, idx) => {
              const latest = Number(series[series.length - 1]?.[idx] ?? 0);
              const pts = _polylinePoints(series, idx);
              const isGyro = ch.startsWith("g");
              return (
                <div key={ch} className={styles.sparkCard}>
                  <div className={styles.sparkTop}>
                    <span className={styles.chLabel}>{ch}</span>
                    <strong className={styles.chVal}>{latest.toFixed(3)}</strong>
                  </div>
                  <svg viewBox="0 0 120 32" className={styles.sparkSvg} aria-label={`${ch} waveform`}>
                    <line x1="0" y1="16" x2="120" y2="16" className={styles.midLine} />
                    <polyline
                      fill="none"
                      stroke={isGyro ? "var(--sf-blue)" : "var(--sf-sensor-imu)"}
                      strokeWidth="1.6"
                      points={pts}
                    />
                  </svg>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className={styles.sectionBox}>
        <div className={styles.boxHead}>
          <span className={styles.headTitle}>
            <Satellite size={14} className={styles.gpsIcon} aria-hidden="true" />
            <span>GPS / GNSS Motion State</span>
          </span>
          <span className={styles.metaText}>Heading: {headingDeg}°</span>
        </div>

        {gpsVec.length === 0 ? (
          <div className={styles.empty}>GPS vector not available for this sample.</div>
        ) : (
          <div className={styles.gpsLayout}>
            <div className={styles.gpsGrid}>
              {(gps?.channels || ["x", "y", "speed", "heading"]).map((label, idx) => (
                <div key={label} className={styles.gpsCell}>
                  <span className={styles.gpsLabel}>{label}</span>
                  <strong className={styles.gpsVal}>{Number(gpsVec[idx] ?? 0).toFixed(3)}</strong>
                </div>
              ))}
            </div>
            <div className={styles.compassBox} aria-label={`GPS heading ${headingDeg} degrees`}>
              <svg viewBox="0 0 64 64" className={styles.compassSvg}>
                <circle cx="32" cy="32" r="24" className={styles.compassRing} />
                <g transform={`rotate(${headingDeg} 32 32)`}>
                  <polygon points="32,12 37,36 32,31 27,36" fill="var(--sf-sensor-gps)" />
                </g>
              </svg>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
