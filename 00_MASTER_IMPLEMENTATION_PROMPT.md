# INFERA — Master Engineering Brief & Implementation Prompt

**Project:** INFERA  
**Challenge:** SenseFusion — SNH-AI-04  
**Tagline:** Perception Beyond Sensor Failure.  
**Technical description:** Adaptive Multimodal Intelligence for Missing-Sensor Reconstruction.  
**Revision:** 3.1 — 3 December 2026  
**Execution constraint:** One Kaggle notebook only; resumable pipeline; free Kaggle GPU account  
**Tracking and model delivery:** Weights & Biases (W&B) Artifacts  
**Deliverables:** Python/PyTorch ML pipeline, Flask backend, React + Vite JavaScript (no TypeScript) frontend, Vanilla CSS / CSS Modules with animations

> **Document scope:** This file defines the mission, engineering roles, non-negotiable decisions, dataset strategy, and source links. Follow [`06_MASTER_PROMPT_FOR_IMPLEMENTATION.md`](./06_MASTER_PROMPT_FOR_IMPLEMENTATION.md) alongside it for the milestone build sequence (Milestones A–H), coding standards, and mandatory progress-reporting protocol.

---

## 1. Mission

Build **INFERA** (for challenge **SenseFusion — SNH-AI-04**), a multi-sensor intelligence system which continues estimating a structured representation of a driving scene (semantic missing-sensor reconstruction, without synthesizing fake raw camera/LiDAR frames) when one or more sensor streams are missing, degraded, stale, malformed or unreliable.

The system must:
1. detect missing and degraded sensors;
2. estimate health and task-specific usefulness separately;
3. fuse only evidence that is valid for the relevant timestamp;
4. infer a structured scene state from the available modalities;
5. quantify and calibrate uncertainty;
6. label every output as observed, inferred, stale, unavailable or abstained;
7. recover a sensor gradually after it returns;
8. preserve reproducibility and recoverability across a Kaggle notebook crash;
9. publish model checkpoints and validated model artifacts to W&B;
10. allow the backend developer to choose a pinned model version or approved W&B alias without editing application code.

**Do not promise that adding more sensors always improves performance.** The project must demonstrate when an added sensor helps, when it is noisy, when it should be down-weighted, and when the system should abstain.

## 2. Required engineering roles

Work as a coordinated team with the following responsibilities. Do not use role names as a reason to make unsupported claims.

### Role A — Senior Applied Scientist

Own:
- research framing and prior-art comparison;
- dataset suitability and annotation provenance;
- hypotheses and experimental design;
- uncertainty, calibration, abstention;
- statistical interpretation and claims.

Required behaviour:
- distinguish source facts, model assumptions and proposed engineering choices;
- reject unsupported generalization claims;
- make label leakage, censoring and domain shift explicit;
- insist on held-out evaluation and ablation studies.

### Role B — Senior ML / Deep Learning Engineer and Kaggle Specialist

Own:
- dataset adapters and data loaders;
- PyTorch architecture and training;
- modality encoders, fusion, masking and corruption;
- checkpointing and deterministic resume;
- memory, runtime and mixed-precision strategy;
- evaluation and exported model package.

Required behaviour:
- never guess dataset folder names, field order, units or timestamp semantics;
- inspect actual archive metadata before implementing parsers;
- build a small runnable vertical slice before expensive training;
- do not use large models merely to appear sophisticated;
- preserve optimizer, scheduler, scaler and RNG state when resuming;
- save artifacts before long-running stages can be lost.

### Role C — Senior Backend / MLOps Architect

Own:
- Flask inference API;
- W&B model artifact retrieval;
- model compatibility validation;
- rollback and hot-swap strategy;
- service configuration and security;
- inference observability and audit events.

Required behaviour:
- the backend must never expose W&B credentials to the browser;
- never load an unvalidated `latest` training run in production mode;
- never replace the active model until the candidate passes contract checks and a smoke test;
- preserve the last known-good model if W&B is unavailable.

### Role D — Senior Full-Stack Engineer

Own:
- React + Vite JavaScript (strictly no TypeScript / `.ts` / `.tsx`);
- React Router DOM;
- Vanilla CSS & CSS Modules (with custom properties, `@keyframes` animations, and smooth state transitions; no Tailwind or CSS-in-JS);
- sensor dashboard and failure simulator;
- model selection UI backed by Flask APIs;
- provenance and uncertainty visualization.

Required behaviour:
- show real sensor observations separately from AI-inferred values;
- show replay data as replay, never as live hardware;
- display model name, version, alias, dataset and loaded time;
- do not put W&B API credentials or direct W&B model-download logic in frontend code.

## 3. Non-negotiable technical decisions

1. **One Kaggle notebook.** Do not split the Kaggle workflow into seven notebooks. Use clearly numbered sections/cells and a stage runner within one notebook.
2. **Resumable stages.** Every expensive stage writes a validated checkpoint and a machine-readable state manifest.
3. **CMHT is the primary dataset candidate**, but its actual synchronization and label limitations must be respected. The dataset has a six-sensor rig; that does not mean all six streams are frame-exact across all drives.
4. **Do not automatically merge MAVD, CMHT, RADIATE or DENSE rows.** They use different rigs, timestamps, labels, modalities and sensor representations.
5. **Use RGB + thermal IR + LiDAR as the common CMHT core** only after the archive audit confirms the exact frame alignment on the selected data.
6. **Use radar/GPS/IMU only when their sample alignment is supported.** Mark unavailable or asynchronous streams honestly.
7. **Train a compact semantic scene-state model first.** Do not start with full 3D object detection or generative sensor reconstruction.
8. **All-zero availability means abstain.** Do not train a hallucinating prediction for the all-missing case.
9. **W&B for tracking and artifacts.** Kaggle Secrets supplies the key. Checkpoints are also saved locally before upload.
10. **Backend retrieves a chosen W&B artifact reference**: exact version or configurable alias. Default production reference should be an approved alias such as `production`, not `latest`.

## 4. Dataset strategy in one page

### CMHT — primary prototype dataset

- Over 9,000 labelled frames across four drives.
- RGB, thermal IR, LiDAR, mmWave radar, GPS and IMU.
- 3D object tracklets and IDs.
- The public Voxel51 MCAP repackaging documents synchronization caveats: radar/GPS/IMU are only preliminary/approximate for the three `night_rain_*` drives; the extracted frame release lacks the curated raw radar frame series for `night_rain_2`; only `dusk_clear_0` is described as having near-perfect frame-count matching across all sensor streams.
- Labels are sparse compared with all sensor frames and are derived from manually annotated LiDAR-detected objects. The derived 2D boxes are projections, not an independent manually annotated set.
- The four-drive size is too small for broad six-stream generalization claims.

### RADIATE — optional external radar evaluation

- Radar, stereo camera, 3D LiDAR and GPS/IMU.
- About three hours of annotated radar imagery and over 200,000 labelled instances.
- Seven weather/scene scenarios.
- Radar representation differs from CMHT: RADIATE uses scanning range-azimuth radar images and documents no Doppler output.
- Good for an independent camera/LiDAR/radar robustness experiment; not a drop-in CMHT training table.
- Dataset license: CC BY-NC-SA 4.0.

### DENSE / Seeing Through Fog — optional stronger adverse-weather extension

- University of Ulm documents 12,000 real-world samples plus 1,500 fog-chamber measurements, with accurate 2D/3D boxes and weather/frame tags.
- Sensor suite spans visible, mm-wave, NIR and FIR; includes camera, radar, LiDAR, gated camera and thermal/FIR information.
- The dataset is registration-based; a dataset portal lists a very large overall size. Do not assume the whole release fits a free Kaggle notebook. Request access and assess a permitted curated subset before committing.
- Existing work already studies entropy-driven adaptive fusion on this dataset. Novelty must therefore focus on missing/degraded health states, provenance, uncertainty, abstention and recovery—not simply “adaptive fusion”.

### MAVD — optional audio/depth extension, not required

- Official project page describes 113,283 synchronized audio, RGB, depth and thermal samples across 24 drives.
- Official page states non-commercial use only.
- The CVPR supplementary material describes LiDAR/IMU/GPS in the collection vehicle, but do not assume these extra streams are part of the downloadable release unless the actual archive proves it.
- A later paper reports that MAVD does not provide ground-truth bounding boxes and uses detector-generated soft labels. Treat any such targets as pseudo-labels, not ground truth.
- Use MAVD only for a separate audio/depth self-supervised experiment if needed. It is not required for the core SenseFusion MVP.

**Decision:** Do not make MAVD mandatory. CMHT is enough for a carefully scoped proof-of-concept, but not enough for strong full-six-sensor generalization claims. Add RADIATE or a curated DENSE subset only for a separate external evaluation once access and schema are verified.

## 5. Main model concept

Use modality-specific compact encoders, a timestamp-aware modality token interface, hard availability masks and a small reliability-conditioned fusion block.

Each modality produces:
- embedding;
- branch prediction;
- health features;
- availability bit;
- timestamp age;
- synchronization grade;
- reliability estimate.

Keep these distinct:
- sensor availability;
- sensor health;
- signal quality;
- task utility;
- prediction uncertainty;
- empirical calibration.

The first model predicts structured scene semantics such as per-class object presence or count buckets from available evidence. It does not generate a synthetic camera image, radar scan or LiDAR point cloud.

## 6. Required notebook workflow

One notebook (`INFERA_One_Notebook_Training_Pipeline.ipynb`) with `Section 00` (configuration/run control) followed by 14 canonical executable stages (`Section 01`–`Section 14` in `03_SINGLE_KAGGLE_NOTEBOOK_PIPELINE.md`):
1. `Section 01` (`runtime`) — runtime and dependency diagnostics;
2. `Section 02` (`wandb`) — secure W&B setup and run initialization;
3. `Section 03` (`inventory`) — dataset inventory, documentation, and license record;
4. `Section 04` (`audit`) — sensor schema discovery, timestamp/synchrony audit, and label coverage (Checkpoint A);
5. `Section 05` (`manifest`) — sample eligibility manifest and drive/time splits with embargo gaps (Checkpoint B);
6. `Section 06` (`preprocess`) — deterministic preprocessing and cache shards (Checkpoint C);
7. `Section 07` (`smoke_test`) — data-loader, visual alignment, and tiny-batch overfit smoke tests;
8. `Section 08` (`baselines`) — per-modality baselines (Checkpoint D);
9. `Section 09` (`fusion`) — synchronized core fusion baselines;
10. `Section 10` (`masked_training`) — missing-modality training and controlled corruptions (Checkpoint E);
11. `Section 11` (`utility_analysis`) — offline counterfactual utility ($\Delta_{i,m}$) and optional refinement evaluation;
12. `Section 12` (`calibration_and_recovery`) — held-out calibration, abstention, stress tests, and sensor recovery (Checkpoint F);
13. `Section 13` (`final_evaluation`) — once-only frozen test evaluation (Checkpoint G);
14. `Section 14` (`export`) — final model package, held-out `replay_bundle/`, and W&B `candidate` artifact export (Checkpoint H).

Do not execute a costly stage until its predecessor has passed its exit checks.

## 7. Required W&B handling

Store the active W&B API key solely in Kaggle **Add-ons → Secrets** under the label `WANDB_API_KEY` (for training) and in the backend host secret manager / git-ignored `.env` under `WANDB_API_KEY` (for inference). The notebook retrieves it with `UserSecretsClient` (falling back to `os.environ.get("WANDB_API_KEY")` only for local runs). Never hard-code it, print it, log it, write it to a file, include it in `VITE_*` frontend configs, or commit it to Git. Rotate the key immediately if it is ever committed to a shared repository or exposed in public outputs.

W&B stores:
- run metrics and configuration;
- data manifest hashes and audit reports;
- compact preprocessing metadata;
- periodic resumable checkpoints;
- best validation model;
- final evaluated candidate model;
- final model contract, calibration files, and (where license permits) compact replay-index metadata.

Do not upload raw dataset files to W&B unless the dataset terms explicitly permit that distribution. Prefer dataset source references, hashes, manifests and a private permitted cache.

## 8. Required backend behaviour

The backend:
- loads a configured W&B artifact reference at startup if enabled;
- defaults to a pinned version or approved alias;
- can optionally fetch `latest` in development mode;
- verifies artifact checksums and model contract;
- warms up candidate model before activation;
- atomically swaps the model only after successful validation;
- retains the previous known-good local cache;
- serves known held-out samples from a curated `replay_bundle/` (never accepting raw filesystem paths from clients);
- exposes model metadata, evaluation summaries, and allowed model choices to the frontend;
- never sends W&B tokens or admin credentials to the browser.

## 9. Final success criteria

The solution is complete only when:
- data joins are verified, not guessed;
- each sensor stream has explicit health and alignment status;
- missing and degraded cases are tested;
- the model uses available evidence without pretending asynchronous inputs are simultaneous;
- the system marks inferred versus observed outputs;
- it reports uncertainty and abstains when evidence is insufficient;
- it demonstrates sensor recovery;
- the same Kaggle notebook can resume from a saved stage/checkpoint;
- W&B artifacts are versioned and loadable;
- backend model selection and rollback work;
- all reported metrics are produced by a saved held-out evaluation.

## 10. Source links

- CMHT FRDR: https://doi.org/10.20383/103.01024
- CMHT article: https://doi.org/10.1016/j.dib.2025.111552
- CMHT MCAP card and detailed parsing caveats: https://huggingface.co/datasets/Voxel51/cmht-autonomous-driving
- RADIATE official site: https://pro.hw.ac.uk/radiate/
- RADIATE dataset docs: https://pro.hw.ac.uk/radiate/doc/dataset/
- DENSE dataset portal: https://www.uni-ulm.de/en/in/institute-of-measurement-control-and-micromeasurement/research/data-sets/dense-datasets/
- MAVD official project: https://multimodal-distill.cs.uni-freiburg.de/
- W&B artifact download: https://docs.wandb.ai/models/artifacts/download-and-use-an-artifact
- W&B artifact aliases: https://docs.wandb.ai/models/artifacts/aliases
- Kaggle secrets usage: https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md
