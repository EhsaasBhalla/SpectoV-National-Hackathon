# INFERA — System Architecture & Detailed Requirements

**Project:** INFERA  
**Challenge:** SenseFusion — SNH-AI-04  
**Tagline:** Perception Beyond Sensor Failure.  
**Technical description:** Adaptive Multimodal Intelligence for Missing-Sensor Reconstruction.  
**Revision:** 3.1  
**Product:** Reliability-aware missing-sensor intelligence for road-scene understanding  
**Core framework:** Python 3 / PyTorch  
**Training:** One Kaggle notebook  
**Inference:** Flask  
**Frontend:** React + Vite (JavaScript only, no TypeScript), React Router DOM, Vanilla CSS / CSS Modules with animations

---

## 1. Problem interpretation

The challenge is not asking for an image generator that paints a plausible replacement for a failed camera. It asks for a multimodal system that reasons about information lost when a modality disappears.

SenseFusion therefore estimates a **semantic scene state** from the current valid sensor observations and available context. It records whether each field was observed or inferred, and it refuses unsupported predictions.

### Product output

For each labeled frame/window:
- per-class count bucket (`0`, `1`, `2+`) probabilities and predicted bucket;
- object-class presence probabilities, derived consistently as \(P(\text{present}_c) = 1 - P(\text{bucket}_c = \text{0})\) (unless an explicit auxiliary presence head is later validated and consistency-constrained);
- optional coarse spatial/BEV occupancy summary if label quality supports it;
- sensor health and alignment status;
- per-sensor contribution/gate;
- prediction uncertainty and calibration status;
- observed/inferred/stale/unavailable/abstained provenance;
- decision: `ESTIMATE` or `ABSTAIN`.

### Not an MVP output

- photorealistic RGB frame reconstruction;
- a synthetic sensor scan presented as real measurement;
- safety-critical vehicle actuation;
- complete 3D tracking system;
- guaranteed perception under arbitrary sensor combinations.

## 2. Dataset reality changes the architecture

### CMHT public repackaging caveats

The Voxel51 CMHT card is unusually valuable because it describes actual parsing decisions, not merely the dataset abstract:

1. It identifies four drive episodes: `dusk_clear_0`, `night_rain_0`, `night_rain_1`, `night_rain_2`.
2. It states `is_preliminary_sync=True` for the three night-rain drives. Their LiDAR and cameras are synchronized with one another, but radar/GPS/IMU run independently and are only approximately time-aligned.
3. It states that only `dusk_clear_0` lacks this warning and has near-perfectly matched frame counts across all streams.
4. It states the extracted radar release has no `radar/` folder for `night_rain_2`.
5. It warns that most sensor frames are unlabeled; label topics are sparse.
6. It states the labels represent LiDAR-detected objects, and the published camera/IR 2D boxes are generated projections of the 3D labels.
7. It states sensor topic names differ between drives and that the raw bag's LiDAR/camera header timestamps were unusable; the repackaging replaced them with bag receive times after content-based matching.

Consequences:
- do not join by frame index across sensors;
- do not assume a topic name is stable across drives;
- do not assume every camera timestamp has a label;
- do not treat an absent label message as an empty scene;
- do not feed radar/GPS/IMU as exact frame-level evidence in the three `night_rain_*` drives;
- do not claim six-sensor temporal generalization based on a single exact-sync drive.

### Required synchronization contract

Every modality observation must carry:

```text
sample_id
drive_id
sensor_name
source_timestamp
anchor_timestamp
delta_ms
synchrony_grade = EXACT | APPROXIMATE | UNSAFE | MISSING
is_fresh
is_valid
```

Rules:
- `EXACT`: source metadata proves the sample is synchronized within the documented acquisition tolerance.
- `APPROXIMATE`: timestamp is close but source documents asynchronous or approximate timing.
- `UNSAFE`: no defensible mapping exists.
- `MISSING`: no sample exists.
- `APPROXIMATE` inputs can be used only by a time-aware contextual branch with the offset explicitly provided and separately evaluated. They cannot be fused as same-instant object evidence by default.
- `UNSAFE` and `MISSING` are hard-masked.

Do not invent a 50 ms or 100 ms tolerance because it feels reasonable. Derive tolerance from acquisition rate, timestamp audit and validation experiments; record it per sensor.

## 3. Sensor inventory

### CMHT core streams

| Stream | Documented form | Primary encoder | First model role | Restrictions |
|---|---|---|---|---|
| RGB | 1280×720 image | MobileNetV3-Small / ResNet18 | appearance | camera timestamp mapping must be verified |
| Thermal IR | 640×480 grayscale | one-channel compact CNN | thermal contrast | do not represent it as calibrated temperature without evidence |
| LiDAR | PCD / PointCloud2; fields `[x,y,z,i]` in extracted release | PointNet-style encoder | geometry | labels are based on LiDAR-detected objects; label censoring risk |
| mmWave radar | PCD / PointCloud2; extracted PCD schema described `[x,y,z,v]` | separate point-set encoder | range/motion evidence | missing for `night_rain_2` extracted release; approximate sync in night drives |
| IMU | ROS2 `sensor_msgs/Imu` / source GPS-IMU text | small 1D CNN/GRU | ego-motion context | only use at an alignment grade permitted by the split |
| GPS | ROS2 `NavSatFix` | relative-motion MLP or health-only context | route/ego-motion context | raw absolute position must not become a scene-label shortcut |

### Important data representation rules

- CMHT radar and LiDAR use different features and physics. They must have distinct encoders.
- GPS and IMU must remain independently available/missing. Do not create a single combined `gps_imu_available` flag.
- GPS raw absolute coordinates are not a semantic scene feature. If speed/heading/displacement is derived, document the formula, units and time basis.
- IMU samples need a causal window ending at the anchor timestamp.
- Radar should retain the verified velocity field when present.
- The schema must record coordinate frames and units. A point cloud in `map` frame is not necessarily in the same coordinate basis as LiDAR-frame labels.

## 4. Core architecture

```text
             SENSOR DATA + LABEL TIMELINE
     RGB | IR | LiDAR | Radar | GPS | IMU | 3D Labels
                         |
                         v
             ADAPTER / SCHEMA VALIDATION
       parser | units | frame IDs | timestamp metadata
                         |
                         v
             SYNCHRONIZATION & ELIGIBILITY
        exact / approximate / unsafe / missing
                         |
                         v
                  SENSOR HEALTH
        health state | freshness | quality features
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
         RGB CNN      IR CNN      Point encoders
                                   LiDAR / Radar
             |           |           |
             +-----------+-----------+
                         |
               Motion context encoders
                      IMU / GPS
                         |
                         v
                SENSOR TOKEN INTERFACE
      embedding + mask + time delta + sync grade + quality
                         |
                         v
                RELIABILITY-AWARE FUSION
      hard availability mask + gated late fusion / small attention
                         |
                         v
                 SEMANTIC TASK HEADS
        object presence / count bucket / optional BEV state
                         |
                         v
              UNCERTAINTY & CALIBRATION
          entropy | branch disagreement | calibrator
                         |
                         v
                 ABSTENTION POLICY
                         |
                         v
                 PROVENANCE BUILDER
          observed / inferred / stale / unavailable
                         |
                         v
                FLASK INFERENCE API
                         |
                         v
                  REACT DASHBOARD
```

## 5. Model design

### 5.1 Accuracy-first model

Start with:
- separate sensor-specific encoders;
- embeddings projected to a common dimension (start at 128);
- a hard availability mask;
- small reliability gate;
- concatenation or one/two-layer masked attention;
- compact multi-head classifier.

Do not start with a large multimodal transformer or 3D voxel detector. The CMHT supervised set is small, and expensive capacity is likely to overfit.

### 5.2 Per-sensor encoders

**RGB**
- ImageNet-pretrained MobileNetV3-Small.
- Input 224×224 for first pilot; compare 256 only if data and GPU permit.
- Freeze the majority initially; unfreeze only final blocks after baseline.

**Thermal**
- Separate one-channel CNN.
- Compare random initialization and averaged RGB first-convolution initialization.
- Preserve true grayscale intensity and normalization.

**LiDAR**
- PointNet-style point-set encoder.
- Initial N=1024/2048 sampled points.
- Features `[x,y,z,intensity]`.
- Use point masks for padded points.
- Do not start with PointPillars/large voxel networks.

**Radar (CMHT)**
- Separate PointNet-like or sparse point-set encoder.
- Preserve `[x,y,z,velocity]` only after confirming field names, units and sign.
- Distinguish empty scene returns from sensor failure.

**IMU**
- small causal 1D CNN or GRU over verified accelerometer/gyro channels.
- Include time-gap and frozen-axis diagnostics.

**GPS**
- use health and synchronization first;
- optionally derive relative displacement, speed or heading change from verified fields;
- never let the classifier memorize absolute route coordinates.

### 5.3 Fusion gate

For each valid modality \(m\):

\[
g_m = a_m \cdot s_m \cdot q_m \cdot \sigma(f_m(z_m,r_m,\Delta t_m))
\]

Where:
- \(a_m\): hard availability bit;
- \(s_m\): synchrony eligibility factor (0 for unsafe; a bounded factor for supported approximate context);
- \(q_m\): measured quality estimate;
- \(z_m\): embedding;
- \(r_m\): health-feature vector;
- \(\Delta t_m\): timestamp offset.

Normalize only across eligible sensors:

\[
\alpha_m = \frac{g_m}{\sum_j g_j+\epsilon}
\]

\[
z_f = \sum_m \alpha_m P_m(z_m)
\]

If no eligible evidence remains, return abstention (`ABSTAIN`). A missing sensor must never be represented only by a zero tensor without an explicit mask.

For scene-level decision making (`ESTIMATE` vs. `ABSTAIN`), trigger `ABSTAIN` when any of the following hold:
1. zero eligible modalities remain (\(\sum_m a_m s_m = 0\));
2. all eligible sensors have quality below validated minimum thresholds;
3. the active availability/synchrony mask lies outside the calibrated support groups; or
4. aggregated calibrated predictive uncertainty (e.g., max or mean normalized class entropy across active classes) exceeds the validation-tuned risk–coverage threshold.

### 5.4 Why a learned gate must not immediately control sensor exclusion

The first model should preserve all eligible observations and learn soft weights. A learned gate can incorrectly suppress useful modalities on a small dataset. Only enable hard sensor selection after validation proves non-inferiority and lower end-to-end latency.

### 5.5 Task target and label caveat

The safest first supervised task is:
- per-class count bucket (`0`, `1`, `2+`) trained with 3-class cross-entropy per object class;
- class presence probability derived consistently as \(P(\text{present}_c) = 1 - P(\text{bucket}_c = \text{0})\) (any auxiliary binary presence head added later must prove improved or equivalent held-out calibration/F1 without bucket/presence contradiction).

Optionally add exact count regression or a simple BEV occupancy summary after verifying label density.

The CMHT annotations are manually created 3D boxes for LiDAR-detected objects. The 2D camera/IR labels in the Voxel51 repackaging are derived projections of those 3D boxes. This is not a complete independent ground truth of every object in the entire scene. Phrase the task as estimating **the dataset's annotated LiDAR-detected object set**, not full-world truth.

If a label message is missing, mask the supervised loss for that frame. Do not convert missing annotation into an empty scene.

### 5.6 Label leakage and target bias

The labels originate from LiDAR detections. A LiDAR branch is therefore closer to the label-generation process than RGB/IR/radar/IMU/GPS. This can make LiDAR appear disproportionately strong and can bias missing-LiDAR evaluation.

Mitigations:
- always report each sensor-only baseline;
- report missing-LiDAR performance separately;
- do not present the benchmark as fully independent of LiDAR;
- manually review a small sample of RGB/IR frames independently if time permits;
- keep the original label provenance attached to each sample.

## 6. Innovation that is defensible and measurable

1. **Timestamp-aware missing-sensor fusion:** sync grade and time offset become explicit model inputs, rather than assuming one row means simultaneous sensing.
2. **Reliability versus utility separation:** sensor health, signal quality, usefulness for this task and final predictive uncertainty are separate quantities.
3. **Counterfactual modality contribution:** compare the same sample's loss with versus without one eligible modality, offline on labelled data.
4. **Observed/inferred provenance:** every output field declares which sensors support it.
5. **Mask-conditioned calibration and abstention:** evaluate uncertainty under the supported availability groups.
6. **Recovery protocol:** a returned sensor passes a validation warm-up before its evidence weight is restored.
7. **Optional compute-aware refinement:** a later speed mode may spend more compute on high-value sensors; accuracy-first mode remains the default.

Do not claim these are the first methods of their type. DENSE research already demonstrates entropy-guided adaptive multimodal fusion. The project differentiator is the full operational loop: sync eligibility, sensor state monitoring, explicit provenance, calibration/abstention and sensor recovery.

## 7. Runtime health states

Each stream may be:
- `HEALTHY`
- `DEGRADED`
- `MISSING`
- `STALE`
- `MALFORMED`
- `UNSYNCED`
- `RECOVERING`
- `UNKNOWN`

Health checks:
- RGB: decode/shape, blur, clipping, dynamic range, freeze, age.
- IR: decode, range, saturation, contrast, frozen frame, age.
- LiDAR: finite fraction, point count, spatial spread, frozen scan, stale scan.
- Radar: valid points, point count, velocity validity, repeated scan, stale/unsynced state.
- IMU: gaps, NaN, saturation, frozen axes, implausible jumps.
- GPS: valid fix if provided, gaps, impossible jumps, age.

A quiet scene is not necessarily a failed sensor. Do not classify low signal magnitude alone as a failure.

## 8. Recovery state machine

```text
if stream is malformed:
    state = MALFORMED
elif stream age exceeds max age:
    state = STALE
elif no current observation:
    state = MISSING
elif timestamp relationship is not safe:
    state = UNSYNCED
elif quality remains below entry threshold for N windows:
    state = DEGRADED
elif prior state is MISSING/STALE/DEGRADED/UNSYNCED:
    after K valid samples:
        state = RECOVERING
    after additional validation:
        state = HEALTHY
else:
    state = HEALTHY
```

Use separate enter/exit thresholds (hysteresis). The `K` and `N` values must be measured from the audited stream rate and persisted in `health_thresholds.json` alongside `max_age_ms` and degradation thresholds. Do not call a stream recovered after one packet.

## 9. Output schema and provenance

### Provenance boundary (`OBSERVED` vs. `INFERRED` vs. `ABSTAINED`)

- **`OBSERVED`:** reserved strictly for direct, verified sensor telemetry and per-sensor health/timestamp measurements from currently valid (`HEALTHY` / exact-sync) streams.
- **`INFERRED`:** used for all ML-predicted semantic `scene_state` outputs (including when primary sensors such as LiDAR and RGB are healthy), always accompanied by the contributing `sources`, `support_tier`, and calibrated `uncertainty`.
- **`STALE`:** historical measurement or cached state outside the freshness contract (`max_age_ms`).
- **`UNAVAILABLE`:** stream missing, malformed, unsafe, or unaligned (`MISSING` / `MALFORMED` / `UNSYNCED`).
- **`ABSTAINED`:** semantic output when `decision == "ABSTAIN"` (no speculative class estimate is surfaced).

Example response schema (aligned with Flask `/api/v1/inference/{sample_id}`):

```json
{
  "sample_id": "dusk_clear_0_000142",
  "drive_id": "dusk_clear_0",
  "timestamp": 1700000014.2,
  "decision": "ESTIMATE",
  "abstain_reason": null,
  "support_tier": "partial_core",
  "scene_state": {
    "Car": {
      "count_bucket": "2+",
      "presence_prob": 0.94,
      "bucket_probs": {"0": 0.06, "1": 0.21, "2+": 0.73},
      "status": "INFERRED",
      "sources": ["thermal", "lidar"],
      "uncertainty": "MEDIUM",
      "uncertainty_score": 0.42
    }
  },
  "sensor_status": {
    "rgb": {"state": "MISSING", "available": false, "synchrony_grade": "MISSING", "delta_ms": null, "quality": 0.0, "gate_weight": 0.0, "telemetry_status": "UNAVAILABLE"},
    "thermal": {"state": "HEALTHY", "available": true, "synchrony_grade": "EXACT", "delta_ms": 4.2, "quality": 0.88, "gate_weight": 0.41, "telemetry_status": "OBSERVED"},
    "lidar": {"state": "HEALTHY", "available": true, "synchrony_grade": "EXACT", "delta_ms": 0.0, "quality": 0.93, "gate_weight": 0.59, "telemetry_status": "OBSERVED"},
    "radar_cmht": {"state": "UNSYNCED", "available": false, "synchrony_grade": "APPROXIMATE", "delta_ms": 62.5, "quality": 0.0, "gate_weight": 0.0, "telemetry_status": "UNAVAILABLE"},
    "imu": {"state": "UNSYNCED", "available": false, "synchrony_grade": "APPROXIMATE", "delta_ms": 48.0, "quality": 0.0, "gate_weight": 0.0, "telemetry_status": "UNAVAILABLE"},
    "gps": {"state": "UNSYNCED", "available": false, "synchrony_grade": "APPROXIMATE", "delta_ms": 95.0, "quality": 0.0, "gate_weight": 0.0, "telemetry_status": "UNAVAILABLE"}
  },
  "model_ref": "infera-model:v7",
  "calibration_ref": "calibration:v3",
  "latency_ms": 18.4
}
```

## 10. Dataset modes and experiment profiles

### Profile A — CMHT three-stream common core

Use RGB + thermal + LiDAR on frames/drives where the archive confirms the camera/LiDAR synchronization and labels. This is the best CMHT profile for drive-level evaluation across more than one drive.

### Profile B — CMHT six-stream exact subset

Use RGB + thermal + LiDAR + radar + GPS + IMU only on samples that pass the actual exact-sync audit. The public Voxel51 card indicates this profile is concentrated in `dusk_clear_0`. Use a chronological block split with an embargo gap, not a random frame split. Report as within-drive evaluation, not unseen-drive generalization.

### Profile C — CMHT approximate context

For night-rain drives, RGB/IR/LiDAR may be used as aligned core streams; radar/GPS/IMU remain masked unless a timestamp-aware asynchronous context experiment is explicitly designed and separately evaluated. `night_rain_2` does not have the curated extracted radar frame folder.

### Profile D — RADIATE external experiment

Use a separate RADIATE adapter for radar image, stereo camera, LiDAR and GPS/IMU. Its radar is a scanning range-azimuth image and has no Doppler output. Do not map it directly into the CMHT `[x,y,z,v]` radar point branch.

### Profile E — optional DENSE / MAVD

Only after access, license and schema review. Do not include in core metrics by concatenating rows with CMHT.

## 11. Full-stack component boundaries

### ML package
- dataset adapters;
- synchronization/eligibility engine;
- parsers;
- preprocessor/cache;
- sensor-health engine;
- modality encoders;
- fusion network;
- calibration and abstention;
- provenance builder;
- evaluator/exporter.

### Flask
- model artifact resolver;
- model manager;
- inference service;
- replay service;
- model catalog and activation endpoints;
- health and audit endpoints.

### React
- sensor monitor;
- failure injection/replay;
- scene estimate;
- provenance panel;
- sensor health / recovery timeline;
- model selector;
- metrics dashboard.

## 12. Acceptance criteria

The project must not pass final sign-off unless:
- the synchronization grade exists for every stream/sample;
- no positional frame-index joins exist;
- unlabeled frames do not become negative labels;
- single-sensor baselines are measured;
- full fusion is compared with each valid subset;
- unsupported masks are marked unsupported or abstained;
- uncertainty is calibrated on held-out data;
- model artifact can be downloaded and verified;
- backend model switching is tested and rollback works;
- no exposed W&B token appears in notebook, output, logs, config or Git.
