# INFERA — One-Notebook Kaggle Pipeline & Crash-Recovery Design

**Critical constraint:** This is a single Kaggle notebook, not seven notebooks.  
The notebook is a staged workflow with explicit checkpoints, restart controls and W&B logging.

---

## 1. Design principle

The notebook must be safe to:
- start from the top;
- rerun after a cell failure;
- resume after a Kaggle session ends;
- skip completed preprocessing;
- restore training state from a remote checkpoint;
- export a reproducible model artifact.

Do not depend on in-memory variables surviving a Kaggle interruption. `/kaggle/working` is session-local working storage; a completed Kaggle version can preserve outputs, but an unexpected kernel termination may occur before a notebook version is saved. Therefore remote W&B checkpoint artifacts are used for durable training-state recovery, while the notebook also writes local checkpoints before upload.

## 2. Single-notebook cell layout

Use one notebook named:

`INFERA_One_Notebook_Training_Pipeline.ipynb`

### Section 00 — Project configuration and run control

- project name and dataset source references;
- one global configuration object;
- stage selection;
- run ID and resume setting;
- deterministic seed;
- model/input contract version.

### Section 01 (`runtime`) — Runtime and dependency diagnostics

- Python/PyTorch/CUDA versions;
- actual GPU name and memory;
- free disk space;
- package versions;
- optional packages present/absent;
- internet availability check.

Do not hard-code a P100/T4 assumption. Print the actual accelerator provided to this account.

### Section 02 (`wandb`) — Secure W&B initialization

- retrieve `WANDB_API_KEY` from Kaggle Secrets (or OS env locally);
- log in;
- initialize or resume the W&B run;
- log non-secret configuration.

Never print, save, display, or log the secret value, and never commit raw keys in any notebook or repository file.

### Section 03 (`inventory`) — Dataset inventory and licence/source record

- discover mounted dataset roots;
- inventory files;
- read README/dataformat files;
- store source, version/commit, licence reference and checksum;
- detect CMHT drive IDs and modality file families.

### Section 04 (`audit`) — Sensor schema discovery and timestamp/label audit (Checkpoint A)

- parse each modality using inspected metadata;
- build timestamp mapping and derive per-sensor `sync_tolerances_ms` and stream rates;
- calculate alignment deltas;
- identify exact/approximate/unsafe/missing streams;
- parse label messages;
- calculate label coverage and `class_distribution_by_drive.csv`;
- run sample visual checks.

No training until this stage passes.

### Section 05 (`manifest`) — Manifest, eligibility and drive split (Checkpoint B)

- one row per valid labelled anchor sample;
- retain modality paths, timestamps, offsets and synchrony grades;
- create CMHT core and CMHT full-sensor eligibility profiles;
- create drive/time-based splits;
- add embargo gaps for temporally adjacent windows;
- generate held-out `replay_manifest.csv` (including ordered clips for recovery testing);
- freeze the split manifest.

### Section 06 (`preprocess`) — Deterministic preprocessing/cache (Checkpoint C)

- resize RGB and thermal;
- normalize with training-only stats;
- parse LiDAR and radar;
- parse IMU/GPS only from verified schemas;
- cache compact arrays/shards;
- save preprocessing config and checksums.

### Section 07 (`smoke_test`) — Data-loader and overfit smoke tests

- load 8–32 samples;
- assert all shapes/dtypes;
- visualize a synchronized sample;
- test one-batch forward/backward;
- overfit a tiny sample subset deliberately;
- verify that the model can reduce training loss.

### Section 08 (`baselines`) — Per-modality baselines (Checkpoint D)

- RGB;
- thermal;
- LiDAR;
- radar only on exact eligible rows;
- IMU/GPS as context/health baselines if supported.

The purpose is to know whether each sensor helps, not just produce branches.

### Section 09 (`fusion`) — Core multi-sensor fusion baseline

- RGB + thermal + LiDAR on the verified multi-drive common core;
- optional full CMHT six-stream variant on exact-synchronized records;
- masked concatenation baseline first;
- small reliability-aware gate next.

### Section 10 (`masked_training`) — Missing/degraded sensor training (Checkpoint E)

- sample only supported availability masks;
- apply modality dropout;
- apply sensor-specific corruption;
- preserve full-input samples;
- save epoch-level resumable training checkpoints (Checkpoint E);
- add hard missing, stale and frozen tests.

### Section 11 (`utility_analysis`) — Reliability, counterfactual value and optional refinement

- compare loss with/without each eligible sensor offline (\(\Delta_{i,m}\));
- train a small utility predictor only if data volume supports it;
- keep accuracy-first inference as default;
- enable compute-selection only after validation shows non-inferiority.

### Section 12 (`calibration_and_recovery`) — Calibration, abstention, stress tests and recovery (Checkpoint F)

- held-out calibrator;
- risk–coverage and abstention thresholds;
- per-availability-group calibration when sample support exists;
- seeded corruption stress tests on validation;
- sensor health state machine (`N`, `K`, hysteresis thresholds);
- contiguous-sequence return-after-outage recovery experiments.

### Section 13 (`final_evaluation`) — Frozen test evaluation (Checkpoint G)

- run once against the locked test manifest;
- generate per-mask/per-drive metrics;
- save prediction tables and metrics;
- do not tune thresholds on test.

### Section 14 (`export`) — Final model packaging, replay bundle and W&B Artifact promotion (Checkpoint H)

- model weights;
- model architecture config;
- sensor schema/order;
- preprocessing/normalization;
- class mapping;
- health thresholds;
- calibration;
- model card;
- checksums and test metrics;
- compact held-out `replay_bundle/` (sample payloads, visual thumbnails/point-cloud summaries, and recovery clips);
- log `candidate` artifact;
- `production` alias assigned only after manual acceptance.

---

## 3. Run configuration

Use one config object near the top:

```python
CONFIG = {
    "project": "infera",
    "dataset_profile": "cmht",
    "seed": 42,
    "image_size": 224,
    "lidar_points": 1024,
    "radar_points": 1024,
    # Populated strictly from Section 04 schema/timestamp audit (fail closed if None):
    "imu_window_ms": None,
    "imu_max_samples": None,
    "gps_derived_features": None,
    "sync_tolerances_ms": {},
    "embedding_dim": 128,
    "batch_size": 8,
    "num_workers": 0,
    "max_epochs": 15,
    "checkpoint_every_steps": 250,
    "checkpoint_every_epochs": 1,
    "use_amp": True,
    "wandb_enabled": True,
    "resume": True,
    "force_rebuild_cache": False,
    "run_mode": "accuracy_first",
    "max_replay_samples": 24,
}
```

These are pilot defaults, not validated optimal hyperparameters. Parameters initialized to `None` or `{}` must be populated and validated during Section 04 (`audit`) before downstream stages execute; any unverified stream stays masked (`UNVERIFIED`). The notebook should reduce batch size/point count automatically after an out-of-memory condition and record the change.

Canonical 1-to-1 stage control (`Section 01`–`Section 14`):

```python
STAGES = [
    "runtime",                   # Section 01
    "wandb",                     # Section 02
    "inventory",                 # Section 03
    "audit",                     # Section 04 -> Checkpoint A
    "manifest",                  # Section 05 -> Checkpoint B
    "preprocess",                # Section 06 -> Checkpoint C
    "smoke_test",                # Section 07
    "baselines",                 # Section 08 -> Checkpoint D
    "fusion",                    # Section 09
    "masked_training",           # Section 10 -> Checkpoint E
    "utility_analysis",          # Section 11
    "calibration_and_recovery",  # Section 12 -> Checkpoint F
    "final_evaluation",          # Section 13 -> Checkpoint G
    "export",                    # Section 14 -> Checkpoint H
]

START_STAGE = "runtime"
STOP_AFTER_STAGE = "export"
FORCE_STAGE_REBUILD = set()
```

The notebook must skip a stage only when:
- the output file exists;
- its file hash matches;
- its config hash matches;
- the stage schema version matches;
- the source manifest hash matches.

Otherwise rebuild or raise a clear mismatch error.

---

## 4. Secure W&B authentication

### Kaggle setup

1. Store your active W&B API key in Kaggle Notebook Editor under **Add-ons → Secrets** with label `WANDB_API_KEY`.
2. Attach/enable that secret for this notebook.
3. Never paste any raw W&B API key into a code cell, Markdown cell, log output, or Git-tracked file. Rotate the key immediately if it is ever committed publicly.

Example:

```python
import os
import wandb

def _load_wandb_secret() -> str | None:
    try:
        from kaggle_secrets import UserSecretsClient
        secret = UserSecretsClient().get_secret("WANDB_API_KEY")
        if secret:
            return secret
    except Exception:
        pass
    return os.environ.get("WANDB_API_KEY")

def init_wandb():
    key = _load_wandb_secret()
    if not key:
        raise RuntimeError("WANDB_API_KEY is not set in Kaggle Secrets or environment")

    try:
        wandb.login(key=key, relogin=True)
    finally:
        del key

    return wandb.init(
        entity=os.environ.get("WANDB_ENTITY"),
        project=os.environ.get("WANDB_PROJECT", "infera"),
        job_type="train",
        config=CONFIG,
        resume="allow",
        save_code=True
    )
```

Do not print `key`, `os.environ`, notebook secrets or W&B settings. If W&B is disabled/unavailable, the local checkpoint path must still work.

For local development, provide `WANDB_API_KEY` via an OS environment variable or a git-ignored `.env` file. Kaggle's `UserSecretsClient` is only available inside Kaggle notebooks.

---

## 5. Durable stage state and atomic saves

### 5.1 State manifest

Persist `pipeline_state.json`:

```json
{
  "schema_version": 2,
  "pipeline_name": "infera",
  "wandb_run_id": "stored-run-id",
  "last_completed_stage": "preprocess",
  "active_stage": "baselines",
  "dataset_manifest_hash": "sha256:...",
  "split_manifest_hash": "sha256:...",
  "config_hash": "sha256:...",
  "preprocess_version": "v1",
  "model_contract_version": "v1",
  "resume_artifact_ref": "infera-resume-state:resume",
  "best_model_artifact_ref": null
}
```

Never place secrets in this state file.

### 5.2 Atomic file writing

Write to a temporary file in the same directory, flush it, then replace the target. Do not write directly over the only valid checkpoint.

```python
from pathlib import Path
import os, json, torch

def atomic_torch_save(obj, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, target)

def atomic_json_save(obj, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True))
    os.replace(tmp, target)
```

The temporary checkpoint must be on the same filesystem as the target to preserve atomic rename semantics.

### 5.3 Stage completion

After a stage:
1. validate output schema;
2. calculate hashes;
3. write stage report;
4. save state atomically;
5. optionally upload a small artifact;
6. mark the stage complete only after artifact upload is confirmed or a local fallback is recorded.

Do not mark a remote artifact as durable before upload completion.

---

## 6. Checkpoint strategy — exact save points

### Checkpoint A — after dataset audit

Save:
- file inventory;
- sensor schema;
- alignment report;
- label coverage;
- licence/source record;
- manifest hashes.

### Checkpoint B — after manifest/split generation

Save:
- sample eligibility table;
- exact/approximate/unsafe synchrony labels;
- drive/time split manifests;
- class distributions;
- exclusions and reasons.

### Checkpoint C — after preprocessing cache

Save:
- cache shard files;
- preprocessing configuration;
- normalization stats;
- cache hashes;
- point-sampling settings.

The raw/derived cache may be large. Prefer Kaggle output/versioning for local cache if within quota. Upload to W&B only if size and dataset terms permit. Never upload restricted raw driving imagery to a public artifact.

### Checkpoint D — after each modality baseline

Save:
- branch weights;
- optimizer state if the branch may be resumed;
- best validation metric;
- branch config;
- normalization and schema.

### Checkpoint E — after each fusion training epoch

Save:
- model;
- optimizer;
- scheduler;
- GradScaler;
- epoch/global step;
- best validation metric;
- class weights;
- run config;
- RNG states;
- sampled mask frequencies.

### Checkpoint F — after calibration

Save:
- calibration parameters;
- calibration split hash;
- calibration method;
- ECE/Brier/NLL;
- mask-group support counts.

### Checkpoint G — after final test

Save:
- test predictions;
- metrics;
- evaluation config;
- data split hash;
- failure-case outputs;
- no model tuning after this point.

### Checkpoint H — final model artifact

Save:
- inference weights;
- model config;
- model contract;
- sensor order;
- input transforms;
- health thresholds;
- class mapping;
- calibration;
- model card;
- evaluation metrics;
- artifact manifest.

---

## 7. Training checkpoint contents and exact resume

A training checkpoint should include:

```python
checkpoint = {
    "model_state": model.state_dict(),
    "optimizer_state": optimizer.state_dict(),
    "scheduler_state": scheduler.state_dict() if scheduler else None,
    "grad_scaler_state": scaler.state_dict() if scaler else None,
    "epoch": epoch,
    "global_step": global_step,
    "next_batch_index": next_batch_index,
    "best_validation_metric": best_metric,
    "config": CONFIG,
    "dataset_manifest_hash": dataset_manifest_hash,
    "split_manifest_hash": split_manifest_hash,
    "model_contract_version": MODEL_CONTRACT_VERSION,
    "torch_rng_state": torch.get_rng_state(),
    "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    "numpy_rng_state": np.random.get_state(),
    "python_rng_state": random.getstate(),
    "mask_sampler_state": mask_sampler_state,
    "train_order": train_order
}
```

### Deterministic resume

For the first reliable implementation:
- checkpoint at epoch boundaries;
- set `num_workers=0`;
- seed random number generators;
- precompute the sample order for each epoch;
- seed augmentation/corruption deterministically using `(global_seed, epoch, sample_id, modality)`;
- save the order and next batch index.

If saving mid-epoch:
- persist permutation and cursor;
- restore sampler state;
- skip exactly completed batches;
- avoid nondeterministic prefetch/worker randomness;
- test a crash/resume run on a short epoch before relying on it.

If exact mid-epoch recovery is not fully implemented, save at epoch boundaries and state that a crash may repeat the current epoch. Do not claim exact resume when it is only approximate.

---

## 8. W&B checkpoint artifact pattern

Log model/training-state artifacts separately from dataset files.

```python
def log_resume_checkpoint(run, checkpoint_path, metadata):
    artifact = wandb.Artifact(
        name="infera-resume-state",
        type="training-state",
        metadata=metadata
    )
    artifact.add_file(str(checkpoint_path), name="checkpoint.pt")
    logged = run.log_artifact(artifact, aliases=["resume"])
    logged.wait()
    return logged
```

The `resume` alias is a moving pointer to the newest successfully uploaded training-state version. Keep version history for recovery. If an upload fails, retain the local checkpoint and mark remote upload as pending; never delete the local file first.

For best validation weights:

```python
def log_best_model(run, model_dir, metadata):
    artifact = wandb.Artifact(
        name="infera-model",
        type="model",
        metadata=metadata
    )
    artifact.add_dir(str(model_dir))
    logged = run.log_artifact(
        artifact,
        aliases=["best-validation", "candidate"]
    )
    logged.wait()
    return logged
```

Do not add the `production` alias from an ordinary training loop. Promotion to production happens after final evaluation and acceptance.

W&B automatically gives artifact versions and a `latest` alias. Custom aliases can reference a validated version. Backend production should use a custom approved alias or a pinned version, not the automatically updated `latest`.

---

## 9. Single-notebook pipeline pseudocode

```text
load CONFIG
check runtime
initialize W&B if enabled
load pipeline_state.json if present

for stage in STAGES:
    if stage is before START_STAGE:
        continue

    verify input hashes and stage dependencies

    if outputs exist and hashes/config match and not force_rebuild:
        mark stage skipped
        continue

    execute stage

    validate output schema and sample counts
    atomically save stage state/checkpoints

    if stage produces a durable checkpoint:
        save local file first
        log W&B artifact
        wait for artifact confirmation
        update state manifest

    if STOP_AFTER_STAGE == stage:
        break
```

The `execute stage` function must be deterministic where practical and must fail with a clear error when source files or schema do not match the audit.

---

## 10. Free Kaggle runtime strategy

- CPU for inventory, metadata, split generation and many data-audit operations.
- GPU only for neural encoder training and model inference.
- cache image transforms and point-cloud parsing outside the epoch loop.
- start with batch size 8 and point count 1024.
- use a compact RGB backbone and small modality encoders.
- use AMP only after a one-batch numerical test.
- checkpoint each epoch; save more often if an epoch is long.
- do not load all raw images/point clouds into GPU memory.
- use lazy loading or memory-mapped cached shards.
- monitor disk and memory before cache expansion.
- if out-of-memory: lower batch size, reduce point count, use gradient accumulation; do not silently remove sensors.
- one failed optional dataset adapter must not prevent the CMHT pipeline from running.

---

## 11. Final notebook outputs

```text
/kaggle/working/infera/
  config.json
  pipeline_state.json
  source_record.md
  inventory/
  manifests/
  audit/
  cache/
  checkpoints/
  calibration/
  evaluation/
  model_export/
  replay_bundle/
  logs/
```

Required final outputs:
- `model_export/` loadable by Flask;
- `replay_bundle/` containing curated held-out replay samples, visual/point-cloud previews, sequential recovery clips, and `replay_index.json` for Flask/React (subject to dataset license checks);
- `evaluation/metrics.json`;
- `evaluation/per_drive_metrics.csv`;
- `evaluation/per_mask_metrics.csv`;
- `evaluation/predictions.csv`;
- `pipeline_state.json`;
- W&B artifact references.

---

## 12. Single-notebook test protocol

Before long training:
1. run from top to the audit stage;
2. restart kernel;
3. run the notebook again and verify audit is skipped if unchanged;
4. run a tiny 2-epoch baseline;
5. interrupt training after an uploaded checkpoint;
6. restart session and restore the W&B `resume` artifact;
7. verify optimizer/scheduler and epoch restore;
8. verify the resumed model can complete an epoch;
9. verify W&B has the expected lineage and artifact versions;
10. only then run the full experiment.

---

## 13. W&B / Kaggle source references

- Kaggle Secrets: https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md
- W&B create/log artifacts: https://docs.wandb.ai/models/artifacts/create-an-artifact
- W&B download/use artifacts: https://docs.wandb.ai/models/artifacts/download-and-use-an-artifact
- W&B custom aliases: https://docs.wandb.ai/models/artifacts/aliases
- PyTorch AMP: https://docs.pytorch.org/docs/stable/amp.html
