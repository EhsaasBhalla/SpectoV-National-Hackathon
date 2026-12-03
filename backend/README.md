# INFERA Backend

**Challenge:** SenseFusion — SNH-AI-04  
**Tagline:** *Perception Beyond Sensor Failure.*  

This directory contains the shared Python ML runtime core (`infera_core/`), SQLAlchemy database persistence layer (`app/db/`), artifact providers (`app/providers/`), and runtime/replay services (`app/services/`) matching [INFERA_One_Notebook_Training_Pipeline.ipynb](../notebook/INFERA_One_Notebook_Training_Pipeline.ipynb).

---

## Implemented Modules

* `infera_core/`
  * `constants.py` — Canonical sensors (`rgb`, `thermal`, `lidar`, `radar_cmht`, `imu`, `gps`), classes (`Car`..`LongVehicle`), count buckets (`0`, `1`, `2+`), health states, and corruption presets.
  * `enums.py` — `StrEnumMixin` plus canonical string Enums (`SensorName`, `SynchronyGrade`, `HealthState`, `TelemetryStatus`, `ProvenanceStatus`, `DecisionType`, `SupportTier`, `UncertaintyBand`, `InferenceMode`, `DeployProfile`, `AuditAction`, `AuditStatus`).
  * `models.py` — All 6 modality encoders, `InferaMultiModalNet`, `InferaEnsembleWrapper`, temperature scaling, entropy uncertainty, and checkpoint loaders.
  * `health.py` — `compute_sensor_health_and_quality` (Laplacian blur, frozen frame/scan via `prev_tensors`, IMU frozen axes, GPS impossible jump), `apply_sensor_corruption`, and `SensorRecoveryStateMachine`.
  * `preprocessing.py` — `.npz` shard loader and post-health tensor normalization.
  * `provenance.py` — `OBSERVED` vs. `INFERRED` vs. `STALE` vs. `UNAVAILABLE` vs. `ABSTAINED` boundary builder.
* `app/config.py` — Validated `WandbSettings`, `AuthSettings`, `ReplaySettings`, `DatabaseSettings` (URL normalization + secret masking), and `ProfileBudget` (`INFERA_DEPLOY_PROFILE=standard | render_free`).
* `app/db/`
  * `mixins.py` — `UUIDPrimaryKeyMixin`, `TimestampMixin`, `SoftDeleteMixin`, `LatencyTrackableMixin`, and `SerializableMixin`.
  * `models.py` — Normalized indexed tables (`inference_runs`, `run_provenance`, `recovery_simulations`, `model_audit_events`, `user_accounts`, `user_sessions`) portable across Neon PostgreSQL and SQLite.
  * `engine.py` — `DatabaseEngineManager` with SSL/pool tuning and automatic local SQLite fallback when a cloud DB is unreachable.
  * `repository.py` — `RunStore` transactional repository with indexed lookups and retention pruning.
* `app/middleware/` — `require_admin_auth` (`AUTH_MODE=local_dev | token` with constant-time comparison) and bounded `AdminRateLimiter` (HTTP `429` + audit rejection logging).
* `app/routes/` & `app/__init__.py` & `wsgi.py` — Flask app factory (`create_app`), CORS configuration, centralized exception-to-HTTP JSON mapping, and versioned blueprints under `/api/v1/*` (`health`, `auth`, `datasets`, `presets`, `drives`, `samples`, `preview/{rgb|thermal|lidar|radar|imu|gps}`, `inference`, `runs`, `provenance`, `recovery`, `models`, `admin/models/{activate|refresh|rollback}`, `evaluation`).
* `app/providers/` — `ModelArtifactProvider` ABC, `LocalArtifactProvider`, and `WandbArtifactProvider` (atomic staging dirs + cached fallback scan).
* `app/services/`
  * `artifact_verifier.py`, `contract_validator.py`, `model_loader.py`, `warmup_service.py`, `model_manager.py` — Verified artifact loading, warmup self-test, thread-safe atomic swap, rollback history (`in_memory` under `standard`, `lazy_reload` + `gc.collect()` under `render_free`), and non-crashing offline fallback.
  * `_cache.py` — O(1) thread-safe `BoundedLRU`.
  * `replay_service.py` — Indexed held-out replay catalog, strict directory-confinement guard, bounded tensor LRU, PNG RGB/pseudo-thermal renderer, LiDAR/Radar BEV extraction, and IMU/GPS telemetry formatting.
  * `sensor_health_service.py` — Pre-normalization health check with bounded per-session previous-frame tracking and alias canonicalization (`radar` -> `radar_cmht`).
  * `inference_service.py` — Calibrated multimodal inference, counterfactual baseline comparison, strict provenance tagging, and atomic `RunStore` persistence.
  * `recovery_service.py` — Contiguous outage (`MISSING` / `DEGRADED` -> `RECOVERING` -> `HEALTHY`) hysteresis simulator bounded by `ProfileBudget.max_recovery_steps`.
  * `evaluation_service.py` — Mtime-cached JSON & stdlib CSV evaluation aggregator (`metrics`, `exact6_metrics`, `calibration`, stress tests, per-drive/per-mask slices) with zero `pandas` dependency.

---

## Runtime Profiles & Cloud Deployment Switch

Set `INFERA_DEPLOY_PROFILE` cleanly via environment variables:

* `standard` (default for local dev / workstation / dedicated GPU or CPU tier): in-memory hot-swap rollback history, larger LRU caches (`64` shards / `128` previews), up to `30` recovery steps, larger DB pool (`5 + 10`).
* `render_free` (optimized for Render Free `512 MB RAM`, `0.1 vCPU`): `torch.set_num_threads(1)`, lazy reload rollback + `gc.collect()` instead of retaining duplicate checkpoints in memory, compact LRU caches (`8` shards / `16` previews), `10`-step recovery cap, and tight Neon connection pooling (`2 + 2`). Use [requirements-render.txt](requirements-render.txt) (CPU-only PyTorch wheel index) when building on Render.

---

## Local Setup & Verification

```bash
cd backend
python -m pip install -r requirements.txt
cp .env.example .env

# Generate a contract-valid local dev fixture into git-ignored local_artifacts/
python scripts/make_dev_bundle.py

# Verify local boot, standard/render_free profiles, DB fallback, and W&B offline fallback
python scripts/verify_local_boot.py

# Run end-to-end integration verification (add --wandb once live artifact is published)
python scripts/verify_e2e.py

# Run unit & integration test suites
python -m pytest tests -v
```

Never place real `WANDB_API_KEY`, `ADMIN_API_TOKEN`, or `DATABASE_URL` credentials inside `.env.example` or any tracked file. Put real credentials only in git-ignored `backend/.env` or your host Secret Manager.
