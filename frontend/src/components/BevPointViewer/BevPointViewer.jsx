import { useState } from "react";
import { Radar, ScanLine } from "lucide-react";

import styles from "./BevPointViewer.module.css";

const RINGS_METERS = [15, 30, 50];

export function BevPointViewer({
  lidarData,
  radarData,
  primaryLabel = "LiDAR",
  secondaryLabel = "Radar",
  loading = false,
  error = null,
}) {
  const [layer, setLayer] = useState("both");

  const lidarPts = Array.isArray(lidarData?.points) ? lidarData.points : [];
  const radarPts = Array.isArray(radarData?.points) ? radarData.points : [];

  const showLidar = layer === "both" || layer === "lidar";
  const showRadar = layer === "both" || layer === "radar";

  return (
    <div className={styles.wrap}>
      <div className={styles.toolbar}>
        <div className={styles.stats}>
          <span className={styles.statBadge} data-sensor="lidar">
            <ScanLine size={12} aria-hidden="true" />
            <span>
              {primaryLabel}: {lidarData?.returned_points ?? 0}/{lidarData?.total_valid_points ?? 0}
            </span>
          </span>
          <span className={styles.statBadge} data-sensor="radar_cmht">
            <Radar size={12} aria-hidden="true" />
            <span>
              {secondaryLabel}: {radarData?.returned_points ?? 0}/{radarData?.total_valid_points ?? 0}
              {radarData && (radarData.returned_points ?? 0) === 0 ? " (unaligned / empty in frame)" : ""}
            </span>
          </span>
        </div>

        <div className={styles.toggleRow} role="group" aria-label="BEV modality filter">
          {[
            { id: "both", label: "Overlay" },
            { id: "lidar", label: primaryLabel },
            { id: "radar", label: secondaryLabel },
          ].map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={styles.toggleBtn}
              aria-pressed={layer === opt.id}
              onClick={() => setLayer(opt.id)}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {error ? (
        <div className={styles.notice}>{error}</div>
      ) : (
        <div className={styles.canvasBox}>
          <svg
            viewBox="-55 -55 110 110"
            className={styles.svg}
            role="img"
            aria-label="Bird's-eye-view LiDAR and mmWave Radar spatial scatter plot"
          >
            {RINGS_METERS.map((r) => (
              <g key={r}>
                <circle cx="0" cy="0" r={r} className={styles.ring} />
                <text x={1.5} y={-r + 3.2} className={styles.ringLabel}>
                  {r}m
                </text>
              </g>
            ))}

            <line x1="-52" y1="0" x2="52" y2="0" className={styles.axis} />
            <line x1="0" y1="-52" x2="0" y2="52" className={styles.axis} />

            {/* Ego-vehicle footprint facing upward (-Y on SVG = forward +X in sensor coordinates) */}
            <polygon points="0,-4 2.4,3 -2.4,3" className={styles.ego} />

            {showLidar &&
              lidarPts.map((pt, idx) => {
                const sx = Number(pt[1]) || 0;
                const sy = -(Number(pt[0]) || 0);
                if (Math.abs(sx) > 54 || Math.abs(sy) > 54) return null;
                const intensity = Math.max(0.35, Math.min(1, Number(pt[3] || 128) / 255));
                return (
                  <circle
                    key={`l_${idx}`}
                    cx={sx}
                    cy={sy}
                    r={0.85}
                    className={styles.lidarPt}
                    style={{ opacity: intensity }}
                  />
                );
              })}

            {showRadar &&
              radarPts.map((pt, idx) => {
                const sx = Number(pt[1]) || 0;
                const sy = -(Number(pt[0]) || 0);
                if (Math.abs(sx) > 54 || Math.abs(sy) > 54) return null;
                const doppler = Number(pt[3]) || 0;
                const vx = Math.max(-5, Math.min(5, doppler * 0.4));
                return (
                  <g key={`r_${idx}`}>
                    {Math.abs(vx) > 0.25 ? (
                      <line x1={sx} y1={sy} x2={sx} y2={sy - vx} className={styles.dopplerTick} />
                    ) : null}
                    <circle cx={sx} cy={sy} r={1.35} className={styles.radarPt} />
                  </g>
                );
              })}
          </svg>
          {loading ? <span className={styles.overlayLabel}>Loading point clouds...</span> : null}
        </div>
      )}

      {!loading && radarPts.length === 0 ? (
        <div className={styles.honestNote}>
          mmWave Radar returned 0 aligned points for this sample (expected when drive lacks exact radar frames — never
          synthesized).
        </div>
      ) : null}
    </div>
  );
}
