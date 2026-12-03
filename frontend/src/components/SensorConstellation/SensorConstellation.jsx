import {
  AlertTriangle,
  Camera,
  Check,
  CircleHelp,
  Clock3,
  Move3d,
  Radar,
  Radio,
  RefreshCw,
  Satellite,
  ScanLine,
  ShieldX,
  Thermometer,
  Unlink,
  X,
} from "lucide-react";

import {
  SENSOR_IDS,
  SENSOR_SHORT_LABELS,
  SENSOR_STATE_LABELS,
  canonicalSensorId,
  normalizeSensorState,
  sensorCssVar,
} from "../../utils/sensorState.js";
import styles from "./SensorConstellation.module.css";

const MODALITY_ICONS = {
  rgb: Camera,
  thermal: Thermometer,
  lidar: ScanLine,
  radar_cmht: Radar,
  imu: Move3d,
  gps: Satellite,
};

const STATE_ICONS = {
  healthy: Check,
  degraded: AlertTriangle,
  missing: X,
  stale: Clock3,
  malformed: ShieldX,
  unsynced: Unlink,
  recovering: RefreshCw,
  unknown: CircleHelp,
};

const SIZE = 520;
const CENTRE = SIZE / 2;
const RADIUS = 183;

function polar(angleDeg, radius) {
  const angle = ((angleDeg - 90) * Math.PI) / 180;
  return {
    x: CENTRE + radius * Math.cos(angle),
    y: CENTRE + radius * Math.sin(angle),
  };
}

function hexagon(radius) {
  return (
    Array.from({ length: 6 }, (_, index) => {
      const point = polar(index * 60, radius);
      return `${index === 0 ? "M" : "L"}${point.x},${point.y}`;
    }).join(" ") + " Z"
  );
}

const DEFAULT_SENSORS = SENSOR_IDS.map((id) => ({
  id,
  label: SENSOR_SHORT_LABELS[id],
}));

export function SensorConstellation({
  sensors = DEFAULT_SENSORS,
  offSensors = [],
  focused = null,
  onNodeClick,
  statusLabels = null,
  interactiveLabel,
  interactive = true,
  showLegend = true,
  legendNote = "Node color identifies modality · icon and text identify reported health",
}) {
  const normOff = offSensors.map(canonicalSensorId);

  const nodes = sensors.map((sensor, index) => {
    const canonId = canonicalSensorId(sensor.id);
    const off = normOff.includes(canonId);
    const state = normalizeSensorState(
      sensor.state || (off ? "missing" : statusLabels?.[sensor.id] || statusLabels?.[canonId] || sensor.statusLabel),
    );
    const point = polar((index * 360) / Math.max(sensors.length, 1), RADIUS);
    return {
      sensor,
      canonId,
      off,
      state,
      point,
      label: sensor.statusLabel || statusLabels?.[sensor.id] || statusLabels?.[canonId] || SENSOR_STATE_LABELS[state],
    };
  });

  const legendStates = [...new Set(nodes.map((n) => n.state))];

  return (
    <div className={styles.wrap}>
      <div className={styles.constellation}>
        <svg
          viewBox={`0 0 ${SIZE} ${SIZE}`}
          className={styles.svg}
          role="img"
          aria-label={`Multimodal intelligence network with ${sensors.length} sensor nodes`}
        >
          <defs>
            <radialGradient id="sf-infera-core-glow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor="var(--sf-teal)" stopOpacity="0.2" />
              <stop offset="100%" stopColor="var(--sf-teal)" stopOpacity="0" />
            </radialGradient>
          </defs>

          <g className={styles.grid} aria-hidden="true">
            {[72, 128, RADIUS].map((radius) => (
              <circle key={radius} cx={CENTRE} cy={CENTRE} r={radius} className={styles.orbit} />
            ))}
            <line x1={CENTRE} y1={48} x2={CENTRE} y2={472} />
            <line x1={48} y1={CENTRE} x2={472} y2={CENTRE} />
            {Array.from({ length: 36 }, (_, idx) => {
              const start = polar(idx * 10, RADIUS + 7);
              const end = polar(idx * 10, RADIUS + (idx % 3 === 0 ? 16 : 11));
              return <line key={idx} x1={start.x} y1={start.y} x2={end.x} y2={end.y} className={styles.tick} />;
            })}
          </g>

          <g aria-hidden="true">
            {nodes.map((node) => (
              <line
                key={node.canonId}
                x1={CENTRE}
                y1={CENTRE}
                x2={node.point.x}
                y2={node.point.y}
                className={styles.signalPath}
                data-state={node.state}
              />
            ))}
          </g>

          <circle cx={CENTRE} cy={CENTRE} r={104} fill="url(#sf-infera-core-glow)" aria-hidden="true" />
          <g aria-hidden="true">
            <circle cx={CENTRE} cy={CENTRE} r={83} className={styles.coreArc} />
            <path d={hexagon(61)} className={styles.coreHex} />
            <path d={hexagon(43)} className={`${styles.coreHex} ${styles.coreHexInner}`} />
            <circle cx={CENTRE} cy={CENTRE} r={7} className={styles.coreDot} />
            <circle cx={CENTRE} cy={CENTRE - 43} r={3} className={styles.coreSatellite} />
            <circle cx={CENTRE + 37} cy={CENTRE + 21} r={3} className={styles.coreSatellite} />
            <circle cx={CENTRE - 37} cy={CENTRE + 21} r={3} className={styles.coreSatellite} />
          </g>
          <text x={CENTRE} y={CENTRE + 24} className={styles.coreTitle} textAnchor="middle">
            ADAPTIVE
          </text>
          <text x={CENTRE} y={CENTRE + 38} className={styles.coreSubtitle} textAnchor="middle">
            INTELLIGENCE CORE
          </text>
        </svg>

        {nodes.map((node) => {
          const ModalityIcon = MODALITY_ICONS[node.canonId] || Radio;
          const StateIcon = STATE_ICONS[node.state] || CircleHelp;
          const nodeStyle = {
            left: `${(node.point.x / SIZE) * 100}%`,
            top: `${(node.point.y / SIZE) * 100}%`,
            "--c": node.sensor.color || sensorCssVar(node.canonId),
          };
          const isFocused = focused ? canonicalSensorId(focused) === node.canonId : false;

          const inner = (
            <>
              <span className={styles.nodeTop}>
                <ModalityIcon size={14} aria-hidden="true" />
                <span className={styles.nodeLabel}>{node.sensor.label || SENSOR_SHORT_LABELS[node.canonId]}</span>
              </span>
              <span className={styles.nodeState}>
                <StateIcon size={11} aria-hidden="true" />
                <span>{node.label}</span>
              </span>
            </>
          );

          return interactive ? (
            <button
              key={node.canonId}
              type="button"
              className={styles.node}
              data-state={node.state}
              data-focus={isFocused ? "true" : "false"}
              style={nodeStyle}
              aria-label={interactiveLabel ? interactiveLabel(node.sensor.id, node.off) : `${node.sensor.label}: ${node.label}`}
              onClick={() => onNodeClick?.(node.sensor.id)}
            >
              {inner}
            </button>
          ) : (
            <div
              key={node.canonId}
              className={styles.node}
              data-state={node.state}
              data-focus={isFocused ? "true" : "false"}
              style={nodeStyle}
            >
              {inner}
            </div>
          );
        })}
      </div>

      {showLegend ? (
        <div className={styles.legend}>
          <div className={styles.legendStates} aria-label="States shown in sensor constellation">
            {legendStates.map((st) => {
              const Icon = STATE_ICONS[st] || CircleHelp;
              return (
                <span key={st} className={styles.stateBadge} data-state={st}>
                  <Icon size={11} aria-hidden="true" />
                  <span>{SENSOR_STATE_LABELS[st]}</span>
                </span>
              );
            })}
          </div>
          <p className={styles.legendNote}>{legendNote}</p>
        </div>
      ) : null}
    </div>
  );
}
