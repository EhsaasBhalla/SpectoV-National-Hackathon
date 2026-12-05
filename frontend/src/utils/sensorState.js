/**
 * Canonical INFERA sensor metadata, alias helpers, and 8-state health taxonomy.
 */

export const PROJECT_NAME = "INFERA";
export const PRODUCT_TAGLINE = "Perception Beyond Sensor Failure.";

export const SENSOR_IDS = ["rgb", "thermal", "lidar", "radar_cmht", "imu", "gps"];

export const SENSOR_LABELS = {
  rgb: "RGB Camera",
  thermal: "Thermal IR",
  lidar: "LiDAR 3D",
  radar_cmht: "mmWave Radar",
  radar: "mmWave Radar",
  imu: "IMU Inertial",
  gps: "GPS / GNSS",
};

export const SENSOR_SHORT_LABELS = {
  rgb: "RGB",
  thermal: "Thermal",
  lidar: "LiDAR",
  radar_cmht: "Radar",
  radar: "Radar",
  imu: "IMU",
  gps: "GPS",
};

export const SENSOR_VISUAL_STATES = [
  "healthy",
  "degraded",
  "missing",
  "stale",
  "malformed",
  "unsynced",
  "recovering",
  "unknown",
];

export const SENSOR_STATE_LABELS = {
  healthy: "Healthy",
  degraded: "Degraded",
  missing: "Missing",
  stale: "Stale",
  malformed: "Malformed",
  unsynced: "Unsynchronised",
  recovering: "Recovering",
  unknown: "Not reported",
};

const DEMONSTRATION_SEQUENCE = [
  "healthy",
  "degraded",
  "missing",
  "stale",
  "unsynced",
  "malformed",
  "recovering",
];

export function canonicalSensorId(id, aliases = null) {
  const key = String(id || "").trim().toLowerCase();
  if (aliases && Object.prototype.hasOwnProperty.call(aliases, key)) {
    return aliases[key];
  }
  if (key === "radar") return "radar_cmht";
  if (key === "ir") return "thermal";
  return key;
}

export function sensorCssVar(id, paletteMap = null, fallbackIndex = 0) {
  const canon = canonicalSensorId(id);
  if (paletteMap && paletteMap[canon]) return paletteMap[canon];
  if (paletteMap && paletteMap[id]) return paletteMap[id];
  const slotIdx = Math.abs(Number(fallbackIndex) || 0) % 8;
  return `var(--sf-sensor-${canon}, var(--sf-slot-${slotIdx}, var(--sf-teal)))`;
}

export function normalizeSensorState(status) {
  const value = String(status || "").trim().toLowerCase();
  if (!value) return "unknown";
  if (value.includes("unsync")) return "unsynced";
  if (value.includes("malform") || value.includes("frozen") || value.includes("jump") || value.includes("invalid")) {
    return "malformed";
  }
  if (value.includes("degrad") || value.includes("unreliable")) return "degraded";
  if (value.includes("stale") || value.includes("outdated")) return "stale";
  if (value.includes("recover") || value.includes("reconnect")) return "recovering";
  if (value.includes("missing") || value.includes("unavailable") || value.includes("offline") || value === "off") {
    return "missing";
  }
  if (value.includes("healthy") || value.includes("active") || value === "ok" || value === "online") {
    return "healthy";
  }
  return "unknown";
}

export function nextDemonstrationState(state) {
  const norm = normalizeSensorState(state);
  const idx = DEMONSTRATION_SEQUENCE.indexOf(norm);
  return DEMONSTRATION_SEQUENCE[(idx + 1) % DEMONSTRATION_SEQUENCE.length] || "healthy";
}

export function formatAuditActor(actor) {
  const key = String(actor || "system").trim().toLowerCase();
  if (key === "startup" || key === "startup_fallback" || key === "startup_cache_fallback") return "System Startup";
  if (key === "local_dev_operator") return "Local Operator";
  if (key === "admin") return "Admin Operator";
  if (key === "system") return "System";
  return actor || "System";
}

export function formatStreamList(ids, shortLabels = SENSOR_SHORT_LABELS, aliases = null) {
  if (!Array.isArray(ids) || ids.length === 0) return "none";
  return ids
    .map((id) => {
      const canon = canonicalSensorId(id, aliases);
      return shortLabels[canon] || shortLabels[id] || SENSOR_SHORT_LABELS[canon] || id;
    })
    .join(", ");
}
