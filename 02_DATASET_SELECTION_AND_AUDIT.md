# INFERA — Dataset Decision, Links, Access and Forensic Audit

**Purpose:** Decide what can honestly be trained, validated, tested and compared on a free Kaggle account.

---

## 1. Executive dataset decision

**CMHT is enough to build the core prototype and demonstrate missing-sensor intelligence, but it is not sufficient by itself to substantiate strong generalization across all six streams and all sensor-failure combinations.**

The reason is not only its size. The more important issues are:
- four drives only;
- most sensor frames are not labelled;
- the public Voxel51 repackaging documents approximate radar/GPS/IMU synchronization in three drives;
- the extracted release lacks the curated radar frame folder for `night_rain_2`;
- the full six-stream exact-sync evaluation is concentrated in one drive;
- annotations are for LiDAR-detected objects, which introduces target bias for missing-LiDAR evaluation.

**MAVD is not required to fix these shortcomings.** It provides valuable audio/depth/thermal data, but its public advertised package is a different modality/task setup and published work notes missing ground-truth boxes. It cannot simply be appended to CMHT rows to enlarge supervised training.

Recommended priority:
1. CMHT for the core proof-of-concept.
2. RADIATE for a separate external radar/camera/LiDAR robustness experiment if time and compute allow.
3. DENSE/Seeing Through Fog as a potentially stronger but access/storage-heavy extension.
4. MAVD only if an audio/depth-specific extension is important.

---

## 2. CMHT Autonomous Dataset

### Official source links

- **FRDR record:** https://doi.org/10.20383/103.01024
- **Article:** https://doi.org/10.1016/j.dib.2025.111552
- **MacDrive share listed in the article:** https://macdrive.mcmaster.ca/d/2d54f23bc41f48bd9a2d/
- **Independent MCAP/FiftyOne repackaging and data card:** https://huggingface.co/datasets/Voxel51/cmht-autonomous-driving

### What the dataset paper says

The 2025 Data in Brief article describes over 9,000 frames at 10–20 Hz from:
- Velodyne LiDAR;
- mmWave radar;
- GPS/IMU;
- color camera;
- infrared camera.

It provides sensor data, raw ROS2 recordings and 3D object tracklets.

### What the public MCAP repackaging clarifies

The Voxel51 card is an independently curated repackaging, not the original official data archive. It provides useful extra parsing notes:

- four continuous drive episodes: `dusk_clear_0`, `night_rain_0`, `night_rain_1`, `night_rain_2`;
- `is_preliminary_sync=True` for the three `night_rain_*` drives;
- LiDAR triggers the two cameras; radar/GPS/IMU run independently and are only approximately aligned in those three night-rain drives;
- `dusk_clear_0` is the only drive described as having near-perfectly matched per-modality frame counts without the preliminary-sync warning;
- extracted radar frame folder is absent for `night_rain_2`;
- most sensor frames are unlabeled; the `Labels_3D` and projected `Labels_2D` topics occur only at selected labelled timestamps;
- the 3D tracklets are manually labelled for LiDAR-detected objects;
- camera and IR 2D boxes are projections of the 3D labels, not separate manually annotated ground truth;
- raw LiDAR/camera header timestamps required correction in the repackaging, and matching required content-based matching rather than assuming the Nth label equals the Nth ROS message.

### Consequences for model development

Do not:
- join modalities by frame number without verification;
- treat `night_rain_*` radar/GPS/IMU as exact simultaneous measurements;
- use radar on `night_rain_2` from the extracted PCD release;
- train on frames with no label message as if they were empty scenes;
- use the projected camera/IR boxes as independent validation labels;
- claim the six-sensor system has four-drive, unseen-route generalization.

Do:
- preserve every original timestamp and computed offset;
- use a `synchrony_grade` per sensor per sample;
- use RGB/IR/LiDAR as the common aligned core only after the original archive confirms it;
- restrict exact six-stream fusion to samples that actually pass the synchrony audit;
- evaluate that profile using chronological blocks within the fully aligned drive and call it within-drive evaluation;
- use leave-one-drive-out only for the sensor subset that is genuinely aligned across drives.

### Is CMHT large enough?

For a hackathon prototype:
- yes, for parser validation, compact model training, controlled failure simulation, sensor-specific baselines, a demonstrable dashboard and a carefully scoped evaluation.

For robust research claims:
- no, not on its own for six-way fusion across multiple unseen drives;
- too few independent drives;
- sparse labels;
- imperfect cross-stream timing in most drives;
- low representation for some classes.

### License

The Voxel51 card says its repackaging is CC0 1.0 per the FRDR record and distinguishes this from the article's CC BY 4.0 text license. Confirm the actual FRDR license and source archive before redistribution. The article license is not automatically the data-file license.

---

## 3. RADIATE — recommended optional external dataset

### Official links

- Main site: https://pro.hw.ac.uk/radiate/
- Dataset documentation: https://pro.hw.ac.uk/radiate/doc/dataset/
- Downloads: https://pro.hw.ac.uk/radiate/download/

### Published dataset facts

Official RADIATE documentation describes:
- about three hours of annotated radar images;
- more than 200,000 labelled instances;
- seven scene/weather scenarios;
- radar, stereo camera, 3D LiDAR and GPS/IMU;
- object classes including car, van, truck, bus, motorbike, bicycle, pedestrian and group of pedestrians;
- 360-degree Navtech scanning radar;
- radar image formats in polar and Cartesian views;
- 32-channel Velodyne LiDAR;
- timestamp files for each sensor;
- GPS/IMU text with documented fields;
- CC BY-NC-SA 4.0 license on the official site.

The RADIATE radar has no Doppler information according to its official documentation. That is an important difference from CMHT's radar point-cloud representation with a velocity-like field.

### How to use RADIATE correctly

Do not concatenate RADIATE rows with CMHT rows and pretend all sensor tensors have the same physical meaning.

Use it for a separate experiment:
- radar-image adapter;
- camera branch;
- LiDAR branch;
- GPS/IMU context;
- its own annotations and split;
- external evaluation under adverse weather.

Optionally pretrain a shared radar embedding only after defining a common coordinate/range representation and validating the domain transfer. Otherwise keep the RADIATE radar encoder separate and compare representations/branch performance.

### Why it helps

It adds independent routes and weather conditions for radar/camera/LiDAR, improving the external robustness story. It does not add thermal, and it does not replace CMHT's thermal branch.

### Limitations

- Radar representation is different.
- Labels are on radar images with their own bounding-box coordinate conventions.
- Sensor rates differ.
- Coordinate transformations and calibration need to be read from the documentation.
- Download requires registration.
- Use only within the CC BY-NC-SA 4.0 terms.

---

## 4. DENSE / Seeing Through Fog — stronger but heavier option

### Official links

- University of Ulm DENSE dataset page: https://www.uni-ulm.de/en/in/institute-of-measurement-control-and-micromeasurement/research/data-sets/dense-datasets/
- Registration form: linked from that page.
- Princeton project page: https://www.cs.princeton.edu/~fheide/AdverseWeatherFusion/
- COVE dataset entry: https://cove.thecvf.com/datasets/578

### Published dataset facts

The University of Ulm page describes:
- 12,000 real-world samples;
- 1,500 controlled fog-chamber samples;
- accurate human 2D and 3D boxes;
- 100,000 annotated objects;
- different weather/illumination conditions;
- visible, mm-wave, NIR and FIR sensing bands;
- RGB/stereo, gated camera, thermal/FIR, radar and LiDAR among the sensor setup.

The dataset page explicitly presents multimodal sensor redundancy under asymmetric sensor failure as a use case.

The COVE entry reports a very large overall dataset size (1 TB). Treat that as a warning about the full release, not an exact Kaggle subset download size.

### Prior-work overlap

The Seeing Through Fog paper already demonstrates entropy-steered adaptive multimodal fusion across LiDAR, RGB, gated camera and radar. Therefore:
- do not claim adaptive sensor fusion itself is novel;
- do not make this dataset the primary choice unless an accessible subset can be used;
- focus the project on explicit sensor health, missing versus degraded states, provenance, calibrated uncertainty, abstention and recovery;
- obtain the data terms and a manageable subset before incorporating it.

### Recommendation

If the team can register and access a manageable subset, DENSE is an excellent external adverse-weather experiment. Do not attempt to pull the full 1 TB release into a free Kaggle session.

---

## 5. MAVD — useful optional audio/depth, not a requirement

### Official link

https://multimodal-distill.cs.uni-freiburg.de/

### Official page facts

The project page describes 113,283 synchronized RGB, depth, thermal and audio samples from 24 drives and 20 locations. The official page states non-commercial use only.

The CVPR supplementary material describes an eight-microphone array and says the collection vehicle also carried LiDAR, IMU and GPS. That statement describes the collection setup; it does not prove every one of these additional sensor streams is included in the downloadable public package. The actual archive must be inspected.

### Ground-truth caveat

A 2025 WACV paper reports that MAVD does not provide ground-truth bounding boxes and that the authors used YOLOv7 to generate soft labels for evaluation. Treat such labels as teacher pseudo-labels, not independent ground truth.

### Recommended use

Use MAVD only if the project explicitly needs:
- audio modality demonstration;
- depth branch pretraining;
- cross-modal self-supervised audio/visual representation learning.

Keep its results separate from CMHT supervised test metrics. Do not merge timestamp rows across datasets. Respect its non-commercial license.

---

## 6. Recommended dataset configuration

### Hackathon path (lowest integration risk)

**Primary:** CMHT.

- Multi-drive common model: RGB + thermal + LiDAR, after verified alignment.
- Full six-stream model: only exact-synchronized records.
- Radar/GPS/IMU are masked on unsupported/asynchronous rows.
- One notebook performs all processing and evaluation.
- Report data limitations and label coverage.

**External:** RADIATE, only if dataset registration/download and a separate adapter fit the available time.

### Research-strength path

**Primary:** CMHT + selected DENSE subset.
- CMHT covers RGB, thermal, LiDAR, radar, GPS/IMU.
- DENSE adds wider adverse-weather variety and independent labelled evaluation.
- Train/evaluate per dataset and per sensor adapter; never report merged scores without a consistent label protocol.

**Optional modality extension:** MAVD for audio/depth, separately.

### What to choose now

Do not download all four datasets. First inspect CMHT and the Kaggle runtime. If CMHT's synchronization and label coverage are acceptable for the prototype, complete the core model. Add one external dataset only when it solves a clear gap:
- RADIATE for external radar;
- DENSE for broad adverse-weather multisensor validation;
- MAVD for audio/depth.

---

## 7. Audit outputs to generate in the notebook

```text
dataset_inventory.csv
drive_inventory.csv
sensor_schema.json
sensor_timestamp_audit.csv
sensor_alignment_report.json
label_coverage.csv
class_distribution_by_drive.csv
sample_eligibility.csv
replay_manifest.csv
license_and_source_record.md
```

`sample_eligibility.csv` must answer:
- which sensors actually exist for this sample?
- are they synchronized?
- is the target labelled?
- which task can this sample supervise?
- what label source created the target?
- can this sample be used in training, validation or test?

Additional audit requirements:
- `class_distribution_by_drive.csv` must quantify per-class positive counts across each drive so rare or zero-support classes in LODO validation/test folds are explicitly handled before freezing `class_mapping.json`.
- `replay_manifest.csv` selects a deterministic, license-verified subset of **held-out** test samples (including contiguous ordered clips for sensor-recovery timeline demos) to be exported into `replay_bundle/` for the Flask/React application without exposing training samples or shipping the full raw archive.

---

## 8. Dataset references

- CMHT article: https://doi.org/10.1016/j.dib.2025.111552
- CMHT FRDR: https://doi.org/10.20383/103.01024
- CMHT detailed MCAP parsing caveats: https://huggingface.co/datasets/Voxel51/cmht-autonomous-driving
- RADIATE: https://pro.hw.ac.uk/radiate/
- RADIATE format: https://pro.hw.ac.uk/radiate/doc/dataset/
- DENSE: https://www.uni-ulm.de/en/in/institute-of-measurement-control-and-micromeasurement/research/data-sets/dense-datasets/
- MAVD: https://multimodal-distill.cs.uni-freiburg.de/
- MAVD WACV 2025 note on missing bounding-box ground truth: https://openaccess.thecvf.com/content/WACV2025W/RWS/papers/Li_Joint_Audio-Visual_Idling_Vehicle_Detection_with_Streamlined_Input_Dependencies_WACVW_2025_paper.pdf
