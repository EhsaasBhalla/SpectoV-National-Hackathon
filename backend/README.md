# INFERA Backend

**Challenge:** SenseFusion — SNH-AI-04  
**Tagline:** *Perception Beyond Sensor Failure.*  

This directory contains the shared Python ML runtime core (`infera_core/`) and artifact lifecycle / provider layer (`app/providers/`, `app/services/`) matching [INFERA_One_Notebook_Training_Pipeline.ipynb](../notebook/INFERA_One_Notebook_Training_Pipeline.ipynb).

---

## Implemented Modules

* `infera_core/`
  * `constants.py` — Canonical sensors (`rgb`, `thermal`, `lidar`, `radar_cmht`, `imu`, `gps`), classes (`Car`..`LongVehicle`), count buckets (`0`, `1`, `2+`), health states, and corruption presets.
  * `models.py` — All 6 modality encoders, `InferaMultiModalNet`, `InferaEnsembleWrapper`, temperature scaling, entropy uncertainty, and checkpoint loaders.
  * `health.py` — `compute_sensor_health_and_quality` (Laplacian blur, frozen frame/scan via `prev_tensors`, IMU frozen axes, GPS impossible jump), `apply_sensor_corruption`, and `SensorRecoveryStateMachine`.
  * `preprocessing.py` — `.npz` shard loader and post-health tensor normalization.
  * `provenance.py` — `OBSERVED` vs. `INFERRED` vs. `STALE` vs. `UNAVAILABLE` vs. `ABSTAINED` boundary builder.
* `app/config.py` — Validated `WandbSettings`, `AuthSettings`, and `ReplaySettings` driven by environment variables (`WANDB_ALLOW_LATEST` guard, zero secrets exposed).
* `app/providers/` — `ModelArtifactProvider` ABC, `LocalArtifactProvider`, and `WandbArtifactProvider` (atomic staging dirs + cached fallback scan).
* `app/services/` — `ArtifactVerifier` (SHA-256 checksums), `ModelContractValidator`, `ModelLoader`, `ModelWarmupService` (shape + all-zero `ABSTAIN` verification), and thread-safe `ModelManager` (atomic swap, rollback history, offline W&B fallback, and non-crashing `degraded_unloaded` startup).

---

## Local Setup & Verification

```bash
cd backend
python -m pip install -r requirements.txt
cp .env.example .env

# Generate a contract-valid local dev fixture into git-ignored local_artifacts/
python scripts/make_dev_bundle.py

# Verify local boot & W&B offline fallback behavior (zero crashes)
python scripts/verify_local_boot.py

# Run unit & integration test suites
python -m pytest tests -v
```

Never place real `WANDB_API_KEY` or `ADMIN_API_TOKEN` values inside `.env.example` or any tracked file. Put real credentials only in git-ignored `backend/.env` or your host Secret Manager.
