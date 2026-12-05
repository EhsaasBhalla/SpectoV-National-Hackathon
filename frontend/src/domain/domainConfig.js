/**
 * Dynamic DomainPack resolver for INFERA frontend.
 * Safely merges backend `/datasets` & `/presets` domain metadata onto CMHT defaults
 * without breaking legacy backends or partial test fixtures.
 */

import { CMHT_DEFAULT_PACK } from "./cmhtDefault.js";
import { canonicalSensorId } from "../utils/sensorState.js";

function _shortDefault(name, id) {
  const s = String(name || id || "");
  if (s.length <= 12) return s;
  return s.split(" ")[0] || id;
}

export function resolveDomainConfig(datasets = null, presets = null, health = null) {
  const remotePack = datasets?.domain_pack && typeof datasets.domain_pack === "object"
    ? datasets.domain_pack
    : null;

  const domainId = String(
    remotePack?.domain_id || datasets?.domain_id || health?.active_model?.domain_id || CMHT_DEFAULT_PACK.domain_id,
  ).trim();
  const isDefaultCmht = domainId.toLowerCase() === "cmht" && !remotePack?.sensors?.length;

  // CRITICAL INVARIANT: Never derive sensorOrder from Object.keys(presets?.corruption_presets),
  // because tests often mock presets with only `{ corruption_presets: { rgb: ["blur"] } }`.
  const sensorOrder =
    Array.isArray(remotePack?.sensor_order) && remotePack.sensor_order.length > 0
      ? remotePack.sensor_order
      : Array.isArray(presets?.sensor_order) && presets.sensor_order.length > 0
        ? presets.sensor_order
        : Array.isArray(datasets?.supported_modalities) && datasets.supported_modalities.length > 0
          ? datasets.supported_modalities
          : CMHT_DEFAULT_PACK.sensor_order;

  const remoteSensorsById = {};
  if (Array.isArray(remotePack?.sensors)) {
    for (const s of remotePack.sensors) {
      if (s?.sensor_id) remoteSensorsById[s.sensor_id] = s;
    }
  }
  const cmhtById = Object.fromEntries(CMHT_DEFAULT_PACK.sensors.map((s) => [s.sensor_id, s]));

  const remoteDisplay = {
    ...(isDefaultCmht ? CMHT_DEFAULT_PACK.sensor_display_names : {}),
    ...(datasets?.sensor_display_names || {}),
    ...(presets?.sensor_display_names || {}),
    ...(remotePack?.sensor_display_names || {}),
  };
  const remoteShort = {
    ...(isDefaultCmht ? CMHT_DEFAULT_PACK.sensor_short_labels : {}),
    ...(remotePack?.sensor_short_labels || {}),
  };

  const sensors = sensorOrder.map((sid, idx) => {
    const base = remoteSensorsById[sid] || cmhtById[sid] || {};
    const displayName = base.display_name || remoteDisplay[sid] || sid;
    const shortLabel = base.short_label || remoteShort[sid] || _shortDefault(displayName, sid);
    const viewerType = base.viewer_type || base.handler_type || (cmhtById[sid]?.viewer_type ?? "vector_telemetry");
    const colorToken = base.color_token || `var(--sf-sensor-${sid}, var(--sf-slot-${idx % 8}))`;
    const presetsList =
      Array.isArray(presets?.corruption_presets?.[sid])
        ? presets.corruption_presets[sid]
        : Array.isArray(base.corruption_presets)
          ? base.corruption_presets
          : [];
    return {
      sensor_id: sid,
      display_name: displayName,
      short_label: shortLabel,
      handler_type: base.handler_type || viewerType,
      viewer_type: viewerType,
      is_core: typeof base.is_core === "boolean" ? base.is_core : idx < 3,
      color_token: colorToken,
      channels: Array.isArray(base.channels) ? base.channels : [],
      corruption_presets: presetsList,
      unit_cost_usd: Number(base.unit_cost_usd ?? 250),
      power_w: Number(base.power_w ?? 2.0),
      slotIndex: idx,
    };
  });

  const aliases = {
    ...(domainId.toLowerCase() === "cmht" ? CMHT_DEFAULT_PACK.aliases : {}),
    ...(remotePack?.aliases || {}),
  };
  for (const s of sensors) {
    if (!aliases[s.sensor_id]) aliases[s.sensor_id] = s.sensor_id;
  }

  const sensorLabels = {};
  const sensorShortLabels = {};
  const sensorPalette = {};
  const sensorViewers = {};
  const defaultUnitAssumption = {};
  for (const s of sensors) {
    sensorLabels[s.sensor_id] = s.display_name;
    sensorShortLabels[s.sensor_id] = s.short_label;
    sensorPalette[s.sensor_id] = s.color_token;
    sensorViewers[s.sensor_id] = s.viewer_type;
    defaultUnitAssumption[s.sensor_id] = { cost_usd: s.unit_cost_usd, power_w: s.power_w };
  }
  for (const [aliasKey, canon] of Object.entries(aliases)) {
    if (sensorLabels[canon] && !sensorLabels[aliasKey]) sensorLabels[aliasKey] = sensorLabels[canon];
    if (sensorShortLabels[canon] && !sensorShortLabels[aliasKey]) sensorShortLabels[aliasKey] = sensorShortLabels[canon];
    if (sensorPalette[canon] && !sensorPalette[aliasKey]) sensorPalette[aliasKey] = sensorPalette[canon];
  }

  const coreSensors =
    Array.isArray(remotePack?.core_sensors) && remotePack.core_sensors.length > 0
      ? remotePack.core_sensors
      : sensorOrder.filter((s) => CMHT_DEFAULT_PACK.core_sensors.includes(s)).length > 0
        ? sensorOrder.filter((s) => CMHT_DEFAULT_PACK.core_sensors.includes(s))
        : sensorOrder.slice(0, Math.min(3, sensorOrder.length));

  const classNames =
    Array.isArray(remotePack?.class_names) && remotePack.class_names.length > 0
      ? remotePack.class_names
      : Array.isArray(datasets?.class_names) && datasets.class_names.length > 0
        ? datasets.class_names
        : CMHT_DEFAULT_PACK.class_names;

  const countBuckets =
    Array.isArray(remotePack?.count_buckets) && remotePack.count_buckets.length > 0
      ? remotePack.count_buckets
      : Array.isArray(datasets?.count_buckets) && datasets.count_buckets.length > 0
        ? datasets.count_buckets
        : CMHT_DEFAULT_PACK.count_buckets;

  const datasetProfiles =
    Array.isArray(remotePack?.dataset_profiles) && remotePack.dataset_profiles.length > 0
      ? remotePack.dataset_profiles
      : Array.isArray(datasets?.dataset_profiles) && datasets.dataset_profiles.length > 0
        ? datasets.dataset_profiles
        : CMHT_DEFAULT_PACK.dataset_profiles;

  const profileCards =
    Array.isArray(remotePack?.profile_cards) && remotePack.profile_cards.length > 0
      ? remotePack.profile_cards
      : domainId.toLowerCase() === "cmht"
        ? CMHT_DEFAULT_PACK.profile_cards
        : datasetProfiles.map((pid) => ({
            id: pid,
            eyebrow: `Profile · ${domainId}`,
            title: pid,
            description: `Contract-validated multimodal profile across ${sensors.map((s) => s.short_label).join(", ")}.`,
            streams: [...sensorOrder],
            badge_tone: "healthy",
            badge_text: "Model Compatible",
          }));

  const defaultQuickMasks = {
    all_streams: Object.fromEntries(sensorOrder.map((s) => [s, true])),
    core_only: Object.fromEntries(sensorOrder.map((s) => [s, coreSensors.includes(s)])),
    ...(sensorOrder[0] ? { [`drop_${sensorOrder[0]}`]: Object.fromEntries(sensorOrder.map((s) => [s, s !== sensorOrder[0]])) } : {}),
    zero_evidence_abstain: Object.fromEntries(sensorOrder.map((s) => [s, false])),
  };

  const quickMasks =
    presets?.quick_masks && Object.keys(presets.quick_masks).length > 0
      ? presets.quick_masks
      : remotePack?.quick_masks && Object.keys(remotePack.quick_masks).length > 0
        ? remotePack.quick_masks
        : domainId.toLowerCase() === "cmht"
          ? CMHT_DEFAULT_PACK.quick_masks
          : defaultQuickMasks;

  const quickMaskLabels = {
    ...(domainId.toLowerCase() === "cmht" ? CMHT_DEFAULT_PACK.quick_mask_labels : {
      all_streams: `All ${sensorOrder.length} Clean`,
      core_only: "Core Only",
      zero_evidence_abstain: "All-Zero (ABSTAIN)",
    }),
    ...(remotePack?.quick_mask_labels || {}),
    ...(presets?.quick_mask_labels || {}),
  };

  const terminology = {
    ...CMHT_DEFAULT_PACK.terminology,
    ...(domainId.toLowerCase() !== "cmht"
      ? {
          sequence_label: "Sequence",
          sequence_label_plural: "Sequences",
          sample_label: "Sample",
          sample_label_plural: "Samples",
          unit_label: remotePack?.display_name || "Autonomous System",
          monitor_title: `${sensorOrder.length}-Stream Telemetry`,
          entity_label: "targets",
        }
      : {}),
    ...(remotePack?.terminology || {}),
  };

  const overviewScenarios =
    Array.isArray(remotePack?.overview_scenarios) && remotePack.overview_scenarios.length > 0
      ? remotePack.overview_scenarios
      : domainId.toLowerCase() === "cmht"
        ? CMHT_DEFAULT_PACK.overview_scenarios
        : [
            { id: "nominal", label: "Nominal Clean", availability_mask: null, corruption_preset: null },
            ...(sensorOrder[0]
              ? [{
                  id: `drop_${sensorOrder[0]}`,
                  label: `Drop ${sensorLabels[sensorOrder[0]]}`,
                  availability_mask: Object.fromEntries(sensorOrder.map((s) => [s, s !== sensorOrder[0]])),
                  corruption_preset: null,
                }]
              : []),
            {
              id: "blackout",
              label: "Total Blackout -> ABSTAIN",
              availability_mask: Object.fromEntries(sensorOrder.map((s) => [s, false])),
              corruption_preset: null,
            },
          ];

  const failureLabScenarios =
    Array.isArray(remotePack?.failure_lab_scenarios) && remotePack.failure_lab_scenarios.length > 0
      ? remotePack.failure_lab_scenarios
      : domainId.toLowerCase() === "cmht"
        ? CMHT_DEFAULT_PACK.failure_lab_scenarios
        : [
            ...(sensorOrder[0] && (presets?.corruption_presets?.[sensorOrder[0]]?.length || sensors[0]?.corruption_presets?.length)
              ? [{
                  id: "primary_corruption",
                  label: `${sensorShortLabels[sensorOrder[0]]} Fault Sev-3`,
                  availability_mask: Object.fromEntries(sensorOrder.map((s) => [s, true])),
                  corruption_preset: {
                    [sensorOrder[0]]: {
                      type: (presets?.corruption_presets?.[sensorOrder[0]] || sensors[0].corruption_presets)[0],
                      severity: 3,
                    },
                  },
                }]
              : []),
            ...(sensorOrder[0]
              ? [{
                  id: "primary_drop",
                  label: `${sensorShortLabels[sensorOrder[0]]} Hardware Drop`,
                  availability_mask: Object.fromEntries(sensorOrder.map((s) => [s, s !== sensorOrder[0]])),
                  corruption_preset: null,
                }]
              : []),
            {
              id: "blackout_abstain",
              label: "Total Blackout → Fail-Safe ABSTAIN",
              availability_mask: Object.fromEntries(sensorOrder.map((s) => [s, false])),
              corruption_preset: null,
            },
          ];

  const recoveryScenarios =
    Array.isArray(remotePack?.recovery_scenarios) && remotePack.recovery_scenarios.length > 0
      ? remotePack.recovery_scenarios
      : domainId.toLowerCase() === "cmht"
        ? CMHT_DEFAULT_PACK.recovery_scenarios
        : sensorOrder.slice(0, 4).map((sid, i) => ({
            id: `${sid}_${i % 2 === 1 ? "degraded" : "dropout"}`,
            label: `${sensorShortLabels[sid]} ${i % 2 === 1 ? "Degraded" : "Dropout"}`,
            faulty_sensor: sid,
            fault_mode: i % 2 === 1 ? "DEGRADED" : "MISSING",
            outage_start: 1,
            outage_end: 3,
            max_steps: 9,
          }));

  const compareScenarios =
    Array.isArray(remotePack?.compare_scenarios) && remotePack.compare_scenarios.length > 0
      ? remotePack.compare_scenarios
      : domainId.toLowerCase() === "cmht"
        ? CMHT_DEFAULT_PACK.compare_scenarios
        : [
            { id: "clean", label: "Baseline Sample", failure_mask: null },
            ...sensorOrder.slice(0, 2).map((sid) => ({
              id: `drop_${sid}`,
              label: `Drop ${sensorShortLabels[sid]} Mask`,
              failure_mask: { [sid]: true },
            })),
          ];

  const mergedUnitAssumptions =
    remotePack?.default_sensor_unit_assumption ||
    (domainId.toLowerCase() === "cmht" ? CMHT_DEFAULT_PACK.default_sensor_unit_assumption : defaultUnitAssumption);

  const getSensorColor = (sid) => {
    const canon = canonicalSensorId(sid, aliases);
    const idx = sensorOrder.indexOf(canon);
    return sensorPalette[canon] || sensorPalette[sid] || `var(--sf-slot-${Math.max(0, idx) % 8})`;
  };

  return {
    domainId,
    displayName: remotePack?.display_name || CMHT_DEFAULT_PACK.display_name,
    description: remotePack?.description || CMHT_DEFAULT_PACK.description,
    isDefaultCmht: domainId.toLowerCase() === "cmht",
    sensors,
    sensorOrder,
    coreSensors,
    aliases,
    sensorLabels,
    sensorShortLabels,
    sensorPalette,
    sensorViewers,
    classNames,
    countBuckets,
    datasetProfiles,
    profileCards,
    quickMasks,
    quickMaskLabels,
    overviewScenarios,
    failureLabScenarios,
    recoveryScenarios,
    compareScenarios,
    terminology,
    unitAssumptions: mergedUnitAssumptions,
    labelProvenance:
      datasets?.label_provenance || remotePack?.label_provenance || CMHT_DEFAULT_PACK.label_provenance,
    getSensorColor,
    getSensorLabel: (sid) => sensorLabels[canonicalSensorId(sid, aliases)] || sensorLabels[sid] || sid,
    getSensorShortLabel: (sid) =>
      sensorShortLabels[canonicalSensorId(sid, aliases)] || sensorShortLabels[sid] || sid,
    formatStreams: (ids) => {
      if (!Array.isArray(ids) || ids.length === 0) return "none";
      return ids
        .map((id) => sensorShortLabels[canonicalSensorId(id, aliases)] || sensorShortLabels[id] || id)
        .join(", ");
    },
  };
}

export const CMHT_RESOLVED_CONFIG = resolveDomainConfig(null, null, null);
