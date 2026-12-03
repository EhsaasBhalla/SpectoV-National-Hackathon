# INFERA — Flask, React, W&B Artifacts and Model Delivery Architecture

---

## 1. Objective

The ML pipeline must publish trained and evaluated model artifacts to W&B. Flask retrieves a developer-selected model artifact and exposes its metadata to the frontend. Developers should be able to change the model version through configuration or an authorized UI action, without changing model-loading code.

The backend must **not** download an arbitrary most-recent training checkpoint by default. A recently uploaded model could be incomplete, poorly evaluated or incompatible with the current API.

---

## 2. W&B project structure

Recommended W&B entity/project:
- entity: configured team/user entity;
- project: `infera`.

Recommended artifacts:

| Artifact | Type | Purpose |
|---|---|---|
| `infera-data-audit` | dataset/metadata | inventory, schema and alignment reports; no raw restricted data |
| `infera-preprocess-manifest` | dataset | cache hashes, transform config, split IDs |
| `infera-resume-state` | training-state | periodic model + optimizer checkpoint |
| `infera-branch-rgb` | model | RGB branch checkpoint |
| `infera-branch-thermal` | model | thermal branch checkpoint |
| `infera-branch-lidar` | model | LiDAR branch checkpoint |
| `infera-branch-radar` | model | CMHT radar branch checkpoint where trained |
| `infera-model` | model | exported inference package |
| `infera-evaluation` | evaluation | frozen test metrics, predictions and plots |

Do not upload all raw sensor files to W&B by default. Upload manifests, hashes, compact outputs and model artifacts. Upload derived caches only if the license permits and storage size is reasonable. Keep projects private while developing.

---

## 3. W&B and admin credentials

### Required setup

Store the active W&B API key only in:
- Kaggle Secrets (`WANDB_API_KEY`) for training;
- Render or the backend host's environment secret manager (or a git-ignored `.env` locally) for inference.

Kaggle secret label:
`WANDB_API_KEY`

Backend environment variables:
- `WANDB_API_KEY` (W&B authentication)
- `AUTH_MODE` (`local_dev` or `token`) and `ADMIN_API_TOKEN` (required when `AUTH_MODE=token` for admin model switching/refresh)

Never:
- hard-code tokens in `.py`, `.ipynb`, `.md`, `.json`, `.env.example` or frontend source;
- print them;
- log all environment variables;
- add secrets to W&B config;
- include secrets in a model artifact;
- commit them to Git;
- send them to the React app or bake them into `VITE_*` variables.

Rotate a key immediately if it is ever committed to a public repository or exposed in shared logs/artifacts. In a shared notebook, show only the secret label and retrieval code. The actual value never appears.

---

## 4. Model artifact contract

Every inference artifact must include:

```text
model_state.pt
model_config.json
model_contract.json
sensor_schema.json
normalization.json
health_thresholds.json
calibration.json
class_mapping.json
metrics_summary.json
model_card.md
artifact_manifest.json
```

`model_contract.json` example:

```json
{
  "contract_version": "infera-inference-v1",
  "task": "scene_state_count_bucket",
  "dataset_profiles": ["cmht-core3", "cmht-exact6"],
  "sensor_order": ["rgb", "thermal", "lidar", "radar_cmht", "imu", "gps"],
  "input_schema_version": "cmht-schema-v1",
  "class_names": ["Car", "Truck", "Van", "Pedestrian", "Bus", "LongVehicle"],
  "count_buckets": ["0", "1", "2+"],
  "preprocess_version": "preprocess-v1",
  "calibration_version": "calibration-v1"
}
```

The final artifact's metadata must contain actual versions/hashes and the model's supported modality profiles. Do not advertise six-stream support if the artifact was trained only on the three-stream profile.

### Held-out Replay Bundle (`replay_bundle/`)

Because the backend host will not mount the multi-GB raw CMHT archive, Notebook Section 14 exports a compact, license-checked `replay_bundle/` built strictly from **held-out test samples** listed in `replay_manifest.csv`:

```text
replay_bundle/
  replay_index.json          # sample IDs, drive IDs, sync profiles, timestamps, recovery sequence clips
  samples/<sample_id>.npz    # preprocessed/serialized sensor tensors + raw-preview thumbnails & downsampled points
  evaluation/                # frozen metrics_summary.json, per_drive_metrics.csv, per_mask_metrics.csv
```

Never serve arbitrary filesystem paths; Flask resolves `{sample_id}` exclusively against `replay_index.json`.

---

## 5. Model references and deployment modes

Configuration:

```text
WANDB_ENABLED=true
WANDB_ENTITY=<entity>
WANDB_PROJECT=infera
WANDB_MODEL_ARTIFACT=infera-model
WANDB_MODEL_REF=production
WANDB_AUTO_FETCH_ON_START=true
WANDB_ALLOW_LATEST=false
MODEL_LOCAL_CACHE=/app/model_cache
MODEL_FALLBACK_ENABLED=true
```

Supported `WANDB_MODEL_REF` values:
- exact artifact version, e.g. `v7`;
- custom alias such as `candidate`, `best-validation`, `staging`, `production`;
- `latest` only when explicitly allowed in a development environment.

### Recommended policies

**Development**
- developer can select an exact version or `candidate`;
- optional `latest` mode for experimentation;
- load on application startup or explicit refresh.

**Production-like demo**
- default to `production` or pinned version;
- only a tested artifact is promoted;
- `latest` is disabled by default;
- use rollback to a previous version.

`latest` is a moving alias automatically assigned to the most recently logged artifact. It is not proof of model quality. W&B custom aliases can point to a chosen artifact version; use this for deployment promotion.

---

## 6. Backend modular architecture

Divide the Flask backend into domain-focused modules (Flask Blueprints + Services + Providers) rather than a single monolithic file:

```text
backend/
  app/
    __init__.py                  # create_app() factory registering blueprints & extensions
    config.py                    # WandbSettings, AuthSettings, ReplaySettings
    routes/
      health_routes.py           # GET /api/v1/health
      model_routes.py            # GET /api/v1/models, /active; POST /admin/models/activate, /refresh
      sample_routes.py           # GET /api/v1/samples, /samples/{sample_id}
      inference_routes.py        # POST /api/v1/inference/{sample_id}
      recovery_routes.py         # POST /api/v1/recovery/simulate
      evaluation_routes.py       # GET /api/v1/evaluation
    providers/
      base.py                    # ModelArtifactProvider interface
      wandb_provider.py          # WandbArtifactProvider
      local_provider.py          # LocalArtifactProvider
    services/
      model_resolver.py          # ModelResolver
      artifact_verifier.py       # ArtifactVerifier
      contract_validator.py      # ModelContractValidator
      model_loader.py            # ModelLoader
      warmup_service.py          # ModelWarmupService
      model_manager.py           # ModelManager (atomic swap + rollback)
      sensor_health_service.py   # SensorHealthService
      inference_service.py       # InferenceService
      provenance_service.py      # ProvenanceService
      recovery_service.py        # RecoveryService
      evaluation_service.py      # EvaluationService
    middleware/
      auth.py                    # AUTH_MODE (local_dev | token) & rate-limit/audit helpers
  wsgi.py
```

### Model registry provider interface

```python
class ModelArtifactProvider:
    def list_allowed_models(self):
        ...

    def resolve(self, artifact_name: str, reference: str):
        # Download exact version/alias into cache and return directory + metadata
        ...

    def verify(self, artifact_dir):
        ...
```

Separate provider abstraction means local development can run without W&B and production can retrieve from W&B.

---

## 7. Model load and safe activation sequence

```text
1. Read deployment config.
2. Resolve configured artifact name and version/alias.
3. Authenticate to W&B using backend secret.
4. Download artifact into a temporary versioned directory.
5. Verify artifact manifest/checksums.
6. Read model_contract.json.
7. Verify task, sensor order, schema, preprocessing and class mapping.
8. Load model into a new candidate object.
9. Run input-shape and inference smoke tests.
10. Warm up candidate model.
11. Compare candidate contract to API-supported contract.
12. If every check passes, atomically set active_model pointer.
13. Keep previous active model and local cache for rollback.
14. Log activation event and model ref.
```

If a W&B fetch or validation fails:
- if local known-good cache exists and fallback is enabled, use it and expose `model_source=local_fallback`;
- otherwise report API not ready;
- never load half-downloaded weights;
- never delete the last known-good cache before candidate validation.

Use atomic directory names:
`model_cache/<artifact-name>/<version-or-digest>/`.

### Startup retrieval versus hot reload

Default:
- load once at process startup;
- optionally refresh through an authenticated admin endpoint;
- never query W&B on each inference request.

Hot swap:
- load candidate beside current model;
- validate and warm it;
- atomically swap pointer;
- let in-flight requests finish with the old model;
- retain rollback artifact.

---

## 8. Backend configuration example

Use environment variables, not literal secrets.

```python
from dataclasses import dataclass
import os

@dataclass(frozen=True)
class WandbSettings:
    enabled: bool = os.getenv("WANDB_ENABLED", "false").lower() == "true"
    entity: str | None = os.getenv("WANDB_ENTITY")
    project: str = os.getenv("WANDB_PROJECT", "infera")
    artifact_name: str = os.getenv("WANDB_MODEL_ARTIFACT", "infera-model")
    model_ref: str = os.getenv("WANDB_MODEL_REF", "production")
    auto_fetch_on_start: bool = os.getenv(
        "WANDB_AUTO_FETCH_ON_START", "false"
    ).lower() == "true"
    allow_latest: bool = os.getenv(
        "WANDB_ALLOW_LATEST", "false"
    ).lower() == "true"
    fallback_enabled: bool = os.getenv(
        "MODEL_FALLBACK_ENABLED", "true"
    ).lower() == "true"
```

Validation:
- if `model_ref == "latest"` and `allow_latest` is false, reject configuration;
- if W&B is enabled and secret is absent, fail startup cleanly or use explicit local fallback;
- if W&B is disabled, load configured local artifact.

---

## 9. W&B artifact retrieval example

```python
import wandb
from pathlib import Path

def download_wandb_model(entity, project, artifact_name, reference, cache_root):
    api = wandb.Api()
    artifact_path = f"{entity}/{project}/{artifact_name}:{reference}"
    artifact = api.artifact(artifact_path, type="model")

    target_root = Path(cache_root)
    target_root.mkdir(parents=True, exist_ok=True)

    download_dir = Path(artifact.download(root=str(target_root)))
    artifact.verify(str(download_dir))

    return download_dir, {
        "artifact_name": artifact_name,
        "requested_ref": reference,
        "version": getattr(artifact, "version", None),
        "digest": getattr(artifact, "digest", None),
        "aliases": list(getattr(artifact, "aliases", []) or []),
        "metadata": dict(getattr(artifact, "metadata", {}) or {})
    }
```

The exact W&B SDK may differ by installed version. Pin/test it in the backend requirements and add an integration test using a known model artifact before deployment.

---

## 10. Model catalog and selection API

### Endpoints

- `GET /api/v1/models`
  - returns active model and the configured/approved model choices;
  - includes model version, alias, task, supported modalities, test metrics and loaded timestamp.

- `GET /api/v1/models/active`
  - returns active artifact reference and model contract.

- `POST /api/v1/admin/models/activate`
  - body: approved `artifact_name` and `reference`;
  - backend validates the requested reference against an allowlist and user permissions;
  - loads and smoke-tests before switching.

- `POST /api/v1/admin/models/refresh`
  - refreshes the configured alias only when allowed;
  - not exposed to unauthenticated users.

- `GET /api/v1/health`
  - includes API readiness, model readiness, W&B connection state (without revealing credentials), active model, replay bundle status, and fallback status.

- `GET /api/v1/samples` and `GET /api/v1/samples/{sample_id}`
  - lists curated held-out replay samples and contiguous recovery clip IDs from `replay_bundle/replay_index.json` (plus preview payloads/metadata for the Sensor Monitor and Failure Lab without exposing filesystem paths).

- `GET /api/v1/evaluation`
  - returns frozen held-out test metrics (`metrics_summary.json`, per-drive and per-mask breakdowns) for the React Evaluation page.

- `POST /api/v1/recovery/simulate`
  - executes a contiguous replay clip with a configured sensor outage start/end window (`MISSING`/`DEGRADED` $\rightarrow$ `RECOVERING` $\rightarrow$ `HEALTHY`) and returns step-by-step states, gate weights, uncertainty, and predictions for the Recovery Timeline page.

### Example activation request

```json
{
  "artifact_name": "infera-model",
  "reference": "production"
}
```

### Security requirements

- protect admin routes with authentication (`AUTH_MODE=token` requiring `Authorization: Bearer <token>` or `X-Admin-Token` matched against `ADMIN_API_TOKEN`; explicit `AUTH_MODE=local_dev` allowed only on localhost development);
- in the React Model Manager UI, prompt the operator for the admin token at runtime and store it only in memory or `sessionStorage`—never embed it in `VITE_*` variables;
- validate every artifact reference against an allowlist;
- do not allow arbitrary external artifact paths from client input;
- add rate limits and activation audit logs;
- never return the W&B token, `ADMIN_API_TOKEN`, or raw W&B settings to frontend;
- use CSRF protection if cookie-based sessions are used.

---

## 11. Inference API contract

`POST /api/v1/inference/{sample_id}`

Example request:

```json
{
  "failure_mask": {
    "rgb": false,
    "thermal": true,
    "lidar": true,
    "radar": false,
    "imu": false,
    "gps": false
  },
  "corruption_preset": {
    "rgb": {"type": "blur", "severity": 2}
  },
  "mode": "accuracy_first"
}
```

The backend must look up a known replay sample; never accept a filesystem path.

Response (aligned with `01_SYSTEM_ARCHITECTURE_AND_REQUIREMENTS.md` Section 9):
- `sample_id`, `drive_id`, `timestamp`;
- `decision`: `"ESTIMATE"` or `"ABSTAIN"`, plus `abstain_reason` (nullable) and `support_tier`;
- `scene_state`: per-class `count_bucket` (`"0"`, `"1"`, `"2+"`), derived `presence_prob`, calibrated `bucket_probs`, provenance `status` (`"INFERRED"` or `"ABSTAINED"`), `sources`, `uncertainty`, and `uncertainty_score`;
- `sensor_status`: per-sensor `state`, `available`, `synchrony_grade`, `delta_ms`, `quality`, `gate_weight`, and `telemetry_status` (`"OBSERVED"`, `"STALE"`, or `"UNAVAILABLE"`);
- `model_ref` (active artifact ref/digest) and `calibration_ref`;
- `latency_ms`.

If the sample is from an approximate-sync profile, the response must expose this. Do not label all six streams `OBSERVED` just because files were loaded, and never tag ML semantic predictions as `OBSERVED`.

---

## 12. Frontend architecture

React + Vite JavaScript (strictly no TypeScript — `.js`/`.jsx` only, no `.ts`/`.tsx` or `tsconfig`), React Router DOM, and Vanilla CSS / CSS Modules with rich keyframe animations and transitions.

Pages:
1. **Overview:** active model, sample/drive, main output, uncertainty.
2. **Sensor Monitor:** RGB/IR preview, LiDAR/radar visualization, IMU/GPS status, timestamp offsets.
3. **Failure Lab:** toggle sensor availability, select corruption presets, rerun inference.
4. **Evidence & Provenance:** list of sensor contributions and observed/inferred markers.
5. **Recovery Timeline:** missing → recovering → healthy state changes.
6. **Model Manager:** choose among backend-approved versions/aliases; display active version and rollback option.
7. **Evaluation:** metrics by dataset profile, drive, availability mask and corruption type.

The frontend calls Flask. It does not import the W&B SDK, does not possess W&B credentials, and never stores admin tokens in `VITE_*` build-time variables (any admin token for `ModelManagerPage.jsx` is entered by the operator at runtime and held only in memory/`sessionStorage`).

### Modular component, page, and API structure

Organize every page and reusable component into its own co-located folder (`<Name>/<Name>.jsx` + `<Name>/<Name>.module.css`), and divide JS API clients by domain module matching the Flask route modules:

```text
frontend/src/
  app/
    App.jsx
    App.module.css
    router.jsx
  pages/
    OverviewPage/
      OverviewPage.jsx
      OverviewPage.module.css
    SensorMonitorPage/
      SensorMonitorPage.jsx
      SensorMonitorPage.module.css
    FailureLabPage/
      FailureLabPage.jsx
      FailureLabPage.module.css
    ProvenancePage/
      ProvenancePage.jsx
      ProvenancePage.module.css
    RecoveryPage/
      RecoveryPage.jsx
      RecoveryPage.module.css
    ModelManagerPage/
      ModelManagerPage.jsx
      ModelManagerPage.module.css
    EvaluationPage/
      EvaluationPage.jsx
      EvaluationPage.module.css
  components/
    SensorStatusCard/
      SensorStatusCard.jsx
      SensorStatusCard.module.css
    TimestampHealthRow/
      TimestampHealthRow.jsx
      TimestampHealthRow.module.css
    SceneStateCard/
      SceneStateCard.jsx
      SceneStateCard.module.css
    UncertaintyPanel/
      UncertaintyPanel.jsx
      UncertaintyPanel.module.css
    ProvenanceTable/
      ProvenanceTable.jsx
      ProvenanceTable.module.css
    FailureControls/
      FailureControls.jsx
      FailureControls.module.css
    ModelVersionSelector/
      ModelVersionSelector.jsx
      ModelVersionSelector.module.css
    ModelHealthBadge/
      ModelHealthBadge.jsx
      ModelHealthBadge.module.css
  api/
    client.js                    # shared fetch wrapper, base URL, error normalization, admin header helper
    health.js                    # /api/v1/health
    models.js                    # /api/v1/models, /active, /admin/models/*
    samples.js                   # /api/v1/samples, /samples/{sample_id}
    inference.js                 # /api/v1/inference/{sample_id}
    recovery.js                  # /api/v1/recovery/simulate
    evaluation.js                # /api/v1/evaluation
  styles/
    tokens.css
    global.css
    animations.css
```

Use one style convention: Vanilla CSS (`tokens.css`, `global.css`, `animations.css`) and CSS Modules (`*.module.css`) with smooth keyframe animations and micro-transitions for sensor state changes (`MISSING` → `RECOVERING` → `HEALTHY`), gate weights, uncertainty gauges, and page/card reveals (respecting `prefers-reduced-motion`). Strictly no TypeScript, no Tailwind, no shadcn/ui, and no CSS-in-JS.

---

## 13. Model switching and rollback test cases

1. Load a valid pinned artifact.
2. Load an approved alias.
3. Attempt an unknown artifact ref — reject.
4. Attempt `latest` with allow-latest disabled — reject.
5. Download succeeds but checksum fails — reject and retain prior model.
6. Download succeeds but input schema differs — reject.
7. Model loads but dummy inference fails — reject.
8. W&B unavailable with local fallback — keep previous known-good model and expose fallback status.
9. Hot swap while requests are running — old in-flight requests complete; subsequent requests use new model.
10. Rollback to previous version — pass.
11. Frontend never receives a W&B API token — verify network payloads and source.
12. Admin activation without permission — reject and audit.

---

## 14. Deployment configuration

Backend environment:
```text
WANDB_ENABLED=true
WANDB_API_KEY=<stored in host secret manager>
WANDB_ENTITY=<configured entity>
WANDB_PROJECT=infera
WANDB_MODEL_ARTIFACT=infera-model
WANDB_MODEL_REF=production
WANDB_AUTO_FETCH_ON_START=true
WANDB_ALLOW_LATEST=false
MODEL_FALLBACK_ENABLED=true
MODEL_LOCAL_CACHE=/app/model_cache
REPLAY_BUNDLE_DIR=/app/replay_bundle
AUTH_MODE=token
ADMIN_API_TOKEN=<stored in host secret manager>
```

Frontend:
```text
VITE_API_BASE_URL=<Flask API URL>
```

Never use `VITE_WANDB_API_KEY`. `VITE_` variables are bundled into browser assets.

The API should still work in local-only mode with a configured artifact directory when W&B is disabled.

---

## 15. W&B references

- Kaggle Secrets: https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md
- Create artifacts: https://docs.wandb.ai/models/artifacts/create-an-artifact
- Download/use artifacts: https://docs.wandb.ai/models/artifacts/download-and-use-an-artifact
- Custom aliases: https://docs.wandb.ai/models/artifacts/aliases
- Model registry overview: https://wandb.ai/site/articles/what-is-an-ML-model-registry/
