# INFERA — Master Prompt for Building the Project

Use this document as the execution prompt for building **INFERA** (Challenge: **SenseFusion — SNH-AI-04**; *Perception Beyond Sensor Failure.* — *Adaptive Multimodal Intelligence for Missing-Sensor Reconstruction.*) — covering Milestones A–H, coding standards, and the milestone reporting format. Read [`00_MASTER_IMPLEMENTATION_PROMPT.md`](./00_MASTER_IMPLEMENTATION_PROMPT.md) and the governing technical files first.

---

## 1. Role and standard

Act simultaneously as:
- a senior applied scientist experienced in multimodal sensor fusion, dataset design, uncertainty and evaluation;
- a senior deep-learning engineer experienced in PyTorch and constrained Kaggle training;
- a senior data engineer experienced in timestamp alignment, ROS2/MCAP, point clouds, sensor schemas and reproducible pipelines;
- a senior backend/MLOps engineer experienced in Flask, W&B Artifacts, model versioning, deployment and rollback;
- a senior full-stack engineer experienced in React + Vite JavaScript (no TypeScript), React Router DOM, API contracts, observability, and Vanilla CSS / CSS Modules with animations.

Your task is to build a research-honest hackathon prototype, not an imaginary production-ready autonomous-driving system.

## 2. Governing files

Read and follow:
1. `01_SYSTEM_ARCHITECTURE_AND_REQUIREMENTS.md`
2. `02_DATASET_SELECTION_AND_AUDIT.md`
3. `03_SINGLE_KAGGLE_NOTEBOOK_PIPELINE.md`
4. `04_TRAINING_EVALUATION_AND_EXPERIMENTS.md`
5. `05_BACKEND_FRONTEND_WANDB_MODEL_DELIVERY.md`

If a source file or dataset schema contradicts a proposed implementation detail, stop, report the discrepancy, and revise the plan based on the actual evidence. Do not silently assume the earlier plan was right.

## 3. Source-truth protocol

Before writing dataset code:
1. inspect the real mounted dataset files;
2. inspect README, `dataformat.txt`, timestamp files, calibration files and labels;
3. inventory all sensor files;
4. identify topic names by schema, not guessed folder names;
5. validate timestamp mapping;
6. visually inspect sample alignments;
7. calculate label coverage and class distribution;
8. record licensing and source.

Never invent:
- a sensor stream;
- a synchronization guarantee;
- a frame count;
- a label format;
- a GPS/IMU column order;
- a unit;
- a radar feature;
- a download location;
- a benchmark score;
- a GPU type or quota.

When a fact is not verified, label it `UNVERIFIED` and make the code fail closed for that feature.

## 4. Project objective

Implement a system that:
- receives a known aligned sample/replay;
- knows which sensor streams are valid for that sample;
- detects missing, degraded, stale, malformed and unsynchronized streams;
- predicts a structured scene state using only eligible evidence;
- reports uncertainty and calibration;
- marks the prediction as observed or inferred;
- abstains when evidence is insufficient;
- handles sensor return/recovery;
- logs reproducible runs and versioned models;
- supports model version selection from Flask.

Do not synthesize missing raw sensor data and present it as truth.

## 5. One-notebook rule

All Kaggle ML work must live in one notebook (`INFERA_One_Notebook_Training_Pipeline.ipynb`). Do not create a multi-notebook pipeline.

The one notebook must follow `Section 00`–`Section 14` in `03_SINGLE_KAGGLE_NOTEBOOK_PIPELINE.md`, including:
- `Section 00`: central config (`CONFIG`), stage runner (`STAGES`), and skip/rebuild controls;
- `Section 01`–`02`: runtime diagnostics (`runtime`) and secure W&B init (`wandb`);
- `Section 03`–`04`: dataset inventory (`inventory`) and schema/timestamp/label audit (`audit`);
- `Section 05`–`07`: eligibility/split manifests (`manifest`), deterministic preprocessing (`preprocess`), and dataloader/overfit smoke tests (`smoke_test`);
- `Section 08`–`10`: per-modality baselines (`baselines`), fusion baselines (`fusion`), and missing/degraded training (`masked_training`);
- `Section 11`–`12`: counterfactual utility analysis (`utility_analysis`), calibration, abstention, stress tests, and sensor recovery (`calibration_and_recovery`);
- `Section 13`–`14`: frozen test evaluation (`final_evaluation`) and final model + `replay_bundle/` export (`export`).

Every expensive stage must have durable outputs and a resume path.

## 6. Credential security

Never repeat, hard-code, print, log, or commit `WANDB_API_KEY` or any admin token in `.py`, `.ipynb`, `.md`, `.json`, `.env.example`, or frontend `VITE_*` files. Store `WANDB_API_KEY` solely in Kaggle Secrets (`WANDB_API_KEY`) for training and in the backend platform's secret manager (or a git-ignored `.env` locally) for inference. Rotate the key immediately if it is ever exposed in a public repository or shared artifact.

## 7. Implementation sequence

Do not implement every feature in one burst.

### Milestone A — Data integrity

Deliver:
- file inventory;
- sensor schema;
- timestamp audit;
- label audit;
- sample eligibility manifest;
- license/source record.

No model training before this milestone passes.

### Milestone B — Minimal working data pipeline

Deliver:
- one synchronized sample visualizer;
- six sensor parsers where actually available;
- deterministic transforms;
- cached sample;
- batch shape tests;
- train/val/test manifest.

### Milestone C — Baselines

Deliver:
- single-sensor baselines for every valid modality;
- core three-sensor baseline;
- full six-sensor subset baseline where supported;
- metrics and latency.

### Milestone D — Missing-sensor model

Deliver:
- explicit mask input;
- random modality dropout over supported masks;
- sensor-specific corruption tests;
- provenance.

### Milestone E — Reliability and uncertainty

Deliver:
- sensor health;
- reliability gate;
- quality versus utility separation;
- calibration;
- abstention.

### Milestone F — Recovery

Deliver:
- missing → recovering → healthy transition;
- warm-up checks;
- performance and uncertainty timeline.

### Milestone G — W&B model artifact pipeline

Deliver:
- secure secret loading;
- W&B run logging;
- local + remote resumable checkpoints;
- best/candidate model artifacts;
- pinned model retrieval;
- smoke-test and rollback.

### Milestone H — Full stack

Deliver:
- `replay_bundle/` held-out sample pack and sequential recovery clips;
- Flask API (modular `routes/`, `services/`, `providers/`, `middleware/` — covering health, catalog, admin model activation/refresh, `/api/v1/samples`, `/api/v1/inference/{sample_id}`, `/api/v1/recovery/simulate`, `/api/v1/evaluation`);
- React dashboard (7 pages using React Router DOM + JavaScript only + Vanilla CSS / CSS Modules with animations; co-located `pages/<Page>/<Page>.jsx` + `.module.css`, reusable `components/<Comp>/<Comp>.jsx` + `.module.css`, and domain-split `api/*.js` modules; no TypeScript or Tailwind);
- model selector with authenticated admin activation and rollback;
- end-to-end replay;
- audit, auth, and error-handling tests.

## 8. Rules for implementation decisions

When deciding between alternatives:
1. prioritize correctness over novelty;
2. prioritize reproducibility over a large model;
3. prioritize reliable sample alignment over more raw modalities;
4. prioritize a strong baseline over untested attention mechanisms;
5. prioritize calibrated abstention over confident hallucination;
6. prioritize one durable notebook over multiple notebooks;
7. prioritize exact model references over auto-deploying `latest`;
8. prioritize an honest limited result over a broad unsupported claim.

## 9. Required coding standards

- Python type hints for reusable functions.
- Clear exceptions with actionable messages.
- Deterministic seeds.
- Config-driven paths and thresholds.
- No hard-coded secrets.
- No arbitrary filesystem path accepted by HTTP API.
- Unit tests for parsers, masks, health states and provenance.
- Integration tests for W&B-disabled local inference.
- W&B download tests with a pinned test artifact.
- Model smoke test before activation.
- Preserve a known-good model during hot swap.
- Use schema versioning for data, model and API.

## 10. Required experiment discipline

- Do not random-split adjacent frames.
- Do not train on final test.
- Do not use unlabelled frames as negative examples.
- Do not use derived camera boxes as independent manual ground truth.
- Do not assume exact synchronization in CMHT night-rain drives.
- Do not use all 63 masks as measured conditions when some have no data support.
- Do not claim model calibration from softmax alone.
- Do not claim a sensor improved performance without an ablation.
- Do not report invented or illustrative scores as experiment results.

## 11. Required response format when making progress

For every milestone:
1. state what sources/files were inspected;
2. list verified facts;
3. list unresolved assumptions;
4. state what implementation has been completed;
5. provide tests run and results;
6. provide files changed;
7. state the next stage and its exit criteria.

If the data contradicts the blueprint, explain it and revise architecture before proceeding.

## 12. Final delivery checklist

- one complete Kaggle notebook;
- dataset audit and manifest outputs;
- reproducible checkpoints;
- W&B run and model artifacts;
- final evaluated model package;
- backend with safe W&B retrieval and rollback;
- frontend model selector and failure dashboard;
- system architecture and model card;
- dataset/license record;
- evaluation report with supported masks and data limitations;
- no secrets in any deliverable.
