# INFERA — System Architecture

**Challenge:** SenseFusion — SNH-AI-04  
**Tagline:** *Perception Beyond Sensor Failure.*

---

## 1. End-to-End Pipeline Overview

INFERA separates offline multimodal training from online failure-resilient serving through a versioned artifact contract:

1. **Kaggle Training Notebook (`notebook/INFERA_One_Notebook_Training_Pipeline.ipynb`):**
   - Performs raw dataset inventory & schema/timestamp auditing (`EXACT`, `APPROXIMATE`, `UNSAFE`, `MISSING` synchrony grades—never frame-index joins).
   - Splits CMHT Core-3 (`rgb`, `thermal`, `lidar`) across drives with chronological held-out validation (`val`), unseen calibration (`calib`), and locked `test`, while evaluating `exact_six` strictly within-drive without leakage.
   - Trains architecture-diverse multimodal ensembles (`MobileNetV3-Small`, `ResNet18`, `DenseNet121` + compact point-set/IMU/GPS encoders) with hard modality masking and metric-optimized CV blending.
   - Fits held-out temperature scaling (`T`) and risk–coverage abstention thresholds, evaluates sensor-health detection & hysteresis recovery clips, and exports a checksummed 11-file `model_export/` contract plus `replay_bundle/`.
2. **Backend Artifact Registry & Inference Core (`backend/`):**
   - Resolves approved model versions/aliases from W&B Artifacts or local disk via `ModelArtifactProvider`.
   - Validates SHA-256 digests (`ArtifactVerifier`), schema/calibration alignment (`ModelContractValidator`), and active + all-zero `ABSTAIN` warmup checks (`ModelWarmupService`) before atomic pointer swapping (`ModelManager`).
   - Supports automatic `local_fallback` (from W&B local cache or `LOCAL_ARTIFACT_DIR`) and non-crashing `degraded_unloaded` standby when W&B is unreachable.
   - Persists inference run trails, field-level epistemic provenance (`OBSERVED` / `INFERRED` / `STALE` / `UNAVAILABLE` / `ABSTAINED`), recovery clip simulations, and model audit logs into **Neon PostgreSQL** (via SSL connection pooling) with automatic **SQLite** fallback.

---

## 2. Deployment Profile Switch (`INFERA_DEPLOY_PROFILE`)

| Setting | `standard` (Local / Workstation / Paid VM) | `render_free` (512 MB RAM / 0.1 vCPU) |
| :--- | :--- | :--- |
| **Dependencies** | `backend/requirements.txt` | `backend/requirements-render.txt` (CPU PyTorch index, zero `scipy`/`pandas`/`pytest`, includes `gunicorn`) |
| **PyTorch CPU Threads** | Runtime default | Bounded (`torch.set_num_threads(1)`) |
| **Rollback Cache** | In-memory live bundle swap (instant) | Path/reference rollback + `gc.collect()` swap (prevents 2x model RAM spike) |
| **Shard / PNG LRU Cache** | 64 shards / 128 previews | 8 shards / 16 previews |
| **DB Pool Size** | Pool 5 / Overflow 10 | Pool 2 / Overflow 2 |
| **Recovery Clip Horizon** | Up to 30 frames | Capped at 10 frames per simulation request |
