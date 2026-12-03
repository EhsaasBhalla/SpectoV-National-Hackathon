# INFERA — Model Training, Experiment Design, Evaluation and Improvement

---

## 1. Model target

Use CMHT's manually annotated 3D tracklets as the training target, with explicit label provenance.

Initial task:
- six object classes from the dataset taxonomy;
- primary supervised head: per-class 3-way count bucket (`0`, `1`, `2+`);
- derived per-class presence probability: \(P(\text{present}_c) = 1 - P(\text{bucket}_c = \text{0})\) (any optional auxiliary presence head must be ablated against this consistent baseline);
- optional exact count auxiliary target.

Class names are documented as `Car`, `Truck`, `Van`, `Pedestrian`, `Bus`, `LongVehicle`. Verify exact JSON values before mapping.

This is a scene-level semantic output, not a claim of full 3D object detection. The 3D boxes can be used for an optional localization extension.

### Label handling

- labels are attached to selected frames only;
- absence of a label message is not proof of an empty scene;
- only train on valid labelled anchors;
- store `label_valid` per task;
- use the tracklet IDs for optional temporal consistency;
- count only objects in the documented annotation coverage;
- record `label_source=manual_lidar_tracklet`.

The labels are LiDAR-detected-object annotations. A missing-LiDAR evaluation cannot establish performance on objects the LiDAR never detected and therefore never labelled. State this limitation.

---

## 2. Dataset profiles

### CMHT Core-3 profile

Modalities:
`[RGB, Thermal, LiDAR]`

Use all drives only after verifying camera/LiDAR alignment and label matches. This profile is best for a drive-held-out evaluation.

### CMHT Exact-6 profile

Modalities:
`[RGB, Thermal, LiDAR, Radar, GPS, IMU]`

Use only rows for which the archive's timestamp audit confirms the sensor pairings. In the public Voxel51 repackaging this is concentrated in `dusk_clear_0`. Use chronological windows and an embargo gap. Report as within-drive evaluation.

### CMHT approximate-ego profile

Radar/GPS/IMU in the night-rain drives are not presumed exact. Use only if:
- the raw source's time basis is understood;
- timestamp offsets are retained;
- asynchronous context is represented with a time delta;
- the model is trained/evaluated specifically for asynchronous context;
- no exact cross-modal object projection is claimed.

For the MVP, mask these streams on rows where timing is unsafe.

---

## 3. Data splitting

### Never split random adjacent frames

Adjacent frames are strongly correlated. Random frame splits can leak:
- same vehicle;
- same road location;
- same weather;
- same object track;
- near-identical images and point clouds.

### Core-3 evaluation

Use leave-one-drive-out (LODO) where feasible:
- test on one drive;
- validation on a separate drive;
- train on remaining drives;
- rotate held-out drive.

Because only four drives exist, variance across folds is large. Report each fold and avoid treating frames as independent sample units for confidence intervals.

### Exact-6 evaluation

Only the verified exact-sync drive is eligible for all six streams. Split by contiguous time blocks:
- train block;
- temporal embargo gap;
- validation block;
- separate gap;
- test block.

The gap should be longer than the temporal context window and enough to prevent adjacent-frame leakage. Determine it from window length and sample rate.

This is not independent-drive generalization. Label it within-drive temporal holdout.

### External data

RADIATE/DENSE must use their own official sequences/splits, parsed labels and sensor adapters. Do not place frames from the same sequence in train and test.

---

## 4. Per-modality baselines

Train each branch independently on the same eligible samples and label protocol.

| Branch | Encoder | Notes |
|---|---|---|
| RGB | pretrained MobileNetV3-Small | compact, freeze most layers first |
| Thermal | one-channel CNN | separate weights; intensity normalization |
| LiDAR | PointNet-style | `[x,y,z,intensity]`, point mask |
| Radar CMHT | PointNet-style | separate radar-specific encoder, retain velocity |
| IMU | small 1D CNN/GRU | only exact/eligible time windows |
| GPS | relative-motion MLP or health-only | never use raw absolute location as target shortcut |

GPS may be non-informative for per-frame object count. If so, report that and keep GPS in synchronization/health rather than forcing it into the classifier.

Metrics:
- per-class F1/recall;
- count bucket accuracy and macro F1;
- confusion matrix;
- Brier/NLL/ECE;
- latency and parameter count.

A branch with no predictive value should not be retained as a semantic contributor merely to advertise more sensors.

---

## 5. Fusion baselines

Compare in order:

1. best individual branch;
2. probability average of eligible branches;
3. masked concatenation + MLP;
4. reliability-gated late fusion;
5. small masked attention block.

All missing inputs require a hard mask. Never let the model interpret a zero placeholder as an actual zero-valued observation.

### Fusion gate

For each eligible sensor:

```text
embedding_m = encoder_m(input_m)
quality_m = health_model(health_features_m)
gate_m = availability_m * synchrony_eligibility_m
         * quality_m * sigmoid(gate_network(embedding_m, time_delta_m))
```

Normalize gates over eligible sensors. Use soft weights first. Only add hard sensor selection after testing.

---

## 6. Training objective

Start with supervised multi-task cross-entropy over the 3-class count bucket \(y_c \in \{0, 1, 2\}\) (`0`, `1`, `2+`) per class \(c \in C\):

\[
L_{task} = \frac{1}{|C|}\sum_{c\in C}
w_c\,CE(\text{logits}_c,y_c)
\]

Include only valid labels. Compute class weights from the training split only and cap extreme weights (e.g., for rare classes such as `Bus` or `LongVehicle`). If a class has zero positive support in a LODO validation or test fold, do not fabricate a metric: report `support=0` explicitly and report macro-F1 both across supported classes in the fold and across the full 6-class taxonomy.

After the basic fusion model is stable, add auxiliary branch supervision:

\[
L = L_{task} + \lambda_{aux}L_{branch}
\]

Optional later:
- teacher distillation;
- consistency loss across masks;
- quality prediction loss;
- utility prediction loss.

Do not add every proposed objective in the first experiment. Add one at a time and retain it only if it improves held-out results.

---

## 7. Modality dropout and 63 masks

Six binary inputs yield 64 theoretical masks including the all-zero case. There are 63 non-empty masks.

However, **not every mask has empirical support** in CMHT because some sensors are absent or not accurately synchronized in some drives. Build a support matrix from the audited sample manifest.

Training:
- sample only eligible masks for the current sample;
- preserve clean full-input examples;
- oversample single-sensor failures;
- sample paired and multi-sensor failures where the base sample contains those sensors;
- use all-zero only as an abstention test.

Do not claim 63 trained/evaluated conditions if the data does not support them. Synthetic masks can demonstrate inference logic, but validation metrics require valid labels and supported input pairings.

---

## 8. Controlled corruption

Corruption is applied after decoding/preprocessing, before the encoder.

| Sensor | Degradation |
|---|---|
| RGB | blur, noise, exposure shift, compression, occlusion, frozen frame |
| Thermal | contrast loss, noise, saturation, blur, frozen frame |
| LiDAR | point dropout, sector dropout, range truncation, coordinate jitter, frozen scan |
| Radar | return dropout, false returns, velocity noise, stale/frozen scan |
| IMU | axis dropout, bias, noise, saturation, frozen values |
| GPS | dropout, timestamp delay, position jitter/jump, invalid fix if available |

Each corruption function:
- takes a seed;
- returns corruption metadata;
- leaves source data untouched;
- records type and severity;
- uses physically meaningful units where known.

Training corruptions and final test corruptions must use different seeds/settings or a separate fixed stress-test manifest.

---

## 9. Reliability and counterfactual sensor value

### Keep concepts separate

- `availability`: did a valid input arrive?
- `health`: is its stream structurally and temporally healthy?
- `quality`: what signal degradations are measured?
- `task_utility`: does including it improve this task?
- `prediction_uncertainty`: how uncertain is the model output?
- `calibration`: do empirical frequencies match stated probabilities?

### Offline counterfactual value

For sample \(i\) and modality \(m\):

\[
\Delta_{i,m}=L(y_i,\hat y_{i,-m})-L(y_i,\hat y_{i,all})
\]

This uses the known label during offline training/evaluation. It is not available directly at live inference.

Use the resulting values to:
- summarize sensor utility by scenario;
- train a small utility estimator if data supports it;
- decide whether a branch should be retained.

Do not call this a causal effect. It is a leave-one-modality-out predictive ablation.

### Accuracy-first rule

All eligible sensor branches contribute unless validation proves a sensor should be down-weighted. The optional compute-aware mode may skip expensive refinement, but must not silently discard raw evidence from the provenance record.

---

## 10. Optional teacher–student training

A full-context teacher can support a partial-context student, but the teacher is not ground truth.

Procedure:
1. train teacher on exact, labelled eligible samples;
2. inspect teacher calibration and error cases;
3. generate teacher logits only for samples where teacher confidence is acceptable;
4. train student using supervised loss plus a small distillation term;
5. retain the same grouped test split;
6. compare against modality-dropout-only student.

Do not include a teacher pseudo-label in the human annotation field. Store `label_source=teacher_pseudo_label`.

---

## 11. Uncertainty and calibration

### Initial uncertainty indicators

- predictive entropy;
- top-two class margin;
- disagreement between available branch predictions;
- optional three-seed ensemble variance.

These indicators are not automatically calibrated probabilities of error.

### Calibration procedure

1. keep a calibration subset separate from training;
2. fit per-class (or shared) temperature scaling on the 3-class count-bucket logits by minimizing held-out NLL;
3. derive calibrated presence probability from the calibrated bucket logits as \(P(\text{present}_c) = 1 - P_{\text{cal}}(\text{bucket}_c = \text{0})\);
4. report Brier, NLL and ECE (both bucket-level and derived presence);
5. report availability-group results;
6. only fit per-mask calibrators if enough independent calibration examples exist;
7. calculate risk–coverage for abstention.

With four drives, per-mask support may be insufficient. Aggregate into a few predeclared groups when necessary:
- all core modalities;
- one core sensor missing;
- two core sensors missing;
- exact-six profile;
- asynchronous/unsupported profile (which should generally be masked, not calibrated).

### Abstain

Compute scene-level predictive uncertainty by aggregating calibrated per-class normalized entropies (or minimum top-two margin across supported classes). Return scene-level `decision = "ABSTAIN"` when any of the following hold:
- no eligible modalities remain (\(\sum_m a_m s_m = 0\));
- all quality scores are below validated thresholds;
- aggregated uncertainty exceeds the validation-tuned risk–coverage threshold or lies outside calibration support;
- the availability/synchrony pattern was not covered by the training/evaluation protocol.

Do not force an answer to every input.

---

## 12. Evaluation metrics

### Task
- macro F1 (reported with per-class support counts; handle zero-support classes in LODO folds explicitly rather than silently imputing 0/1);
- per-class recall/precision;
- count-bucket accuracy;
- exact-count MAE only if target counts are reliable.

### Robustness
- metrics by supported availability mask;
- delta from full-input baseline;
- performance versus corruption severity;
- worst supported failure case;
- per-drive metrics.

### Sensor health
- missing/degraded detection precision and recall;
- false alarm rate;
- time-to-detect;
- frozen-stream detection;
- stale-stream detection.

### Uncertainty
- Brier;
- negative log-likelihood;
- ECE;
- reliability diagrams;
- risk–coverage curve.

### Recovery
Run recovery tests strictly on **contiguous, chronologically ordered** held-out validation/test clips (never randomly shuffled frames):
- number of valid windows (`K`) to transition `MISSING` → `RECOVERING` → `HEALTHY`;
- fusion weight trajectory;
- uncertainty before/during/after return;
- prediction change and accuracy after return.

### System
- p50/p95 inference latency;
- per-branch latency;
- peak GPU memory;
- checkpoint size;
- cache throughput;
- full versus refinement-mode latency.

---

## 13. No-performance-harm protocol

Do not claim sensor count increases accuracy by definition.

Before final test:
1. choose validation metric and non-inferiority margin;
2. compare all eligible sensors with best single-sensor and simple fusion baseline;
3. inspect per-class and per-drive degradation;
4. remove or down-weight a branch if it causes unacceptable validation harm;
5. report the branch's utility and limitation;
6. freeze the model and run test once.

A sensor may remain in the health dashboard while not being used as a semantic prediction branch. That is better than pretending it contributes useful information.

---

## 14. Model improvement loop

Use validation only:

1. inspect errors by drive/weather/class;
2. compare sensor-only branches;
3. inspect synchronization mismatch;
4. inspect quality/gate distributions;
5. check if gains are caused by location/GPS leakage;
6. change one variable at a time;
7. rerun validation with same split;
8. record config and artifact version;
9. freeze chosen candidate;
10. run final test;
11. promote only the evaluated artifact.

Do not keep tuning after viewing final test results and then report those same test metrics as unbiased.

---

## 15. Reproducibility record

Every run must log:
- data source/version/hash;
- licence reference;
- sensor eligibility and timestamp policy;
- label provenance;
- train/validation/test split IDs;
- model config and code version;
- seed;
- preprocessing version;
- mask distribution;
- corruption distribution;
- optimizer/hyperparameters;
- checkpoint hash;
- calibration split/method;
- metrics and artifact reference.

All values should be populated from the actual run, not anticipated numbers.
