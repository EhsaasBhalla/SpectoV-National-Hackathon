# INFERA — Adaptive Multimodal Intelligence for Missing-Sensor Reconstruction

- **Challenge:** SenseFusion — SNH-AI-04
- **Tagline:** *Perception Beyond Sensor Failure.*

INFERA detects sensor degradation and synchronization failures (`HEALTHY`, `MISSING`, `DEGRADED`, `STALE`, `MALFORMED`, `UNSYNCED`, `RECOVERING`, `REVALIDATED`), reconstructs missing modalities from surviving sensors, fuses eligible streams with hard-masked learned quality gates, separates **OBSERVED** evidence from **INFERRED** estimates, calibrates scene uncertainty via temperature scaling and ensemble BALD disagreement, and explicitly **ABSTAINs** when reliable sensor evidence falls below safety requirements.

---

## Included Testing Configuration & Artifacts (`.env` + Git LFS)

- **`.env` included for project testing:** `backend/.env` has been intentionally pushed to this GitHub repository so evaluators and judges can clone and run the application immediately with zero extra setup. Even though `.gitignore` excludes general `.env` files, it includes the explicit `!backend/.env` exception and `backend/.env` is committed directly to `main`, so `git clone` always downloads and checks it out automatically. No `frontend/.env` file is required for local runs (Vite automatically proxies `/api/*` to Flask on `:5000`).
- **Bundled runtime & Kaggle/W&B-trained artifacts (via Git LFS):** All trained model weights and held-out replay/evaluation assets required under `backend/local_artifacts/` (~248 MB across 27 LFS objects) are pushed in Git LFS so every model, replay drive, benchmark, and database view works out-of-the-box right after cloning without downloading raw multi-GB Kaggle training datasets or pulling from W&B:
  - `backend/local_artifacts/catalog/` — `v3-grandmaster` (3-member calibrated multimodal ensemble, ~184 MiB / 193 MB checkpoint tracked via Git LFS), `v2-masked-latent` (baseline comparison checkpoint, ~45.5 MiB / 48 MB tracked via Git LFS), and `aliases.json`.
  - `backend/local_artifacts/replay_bundle/` — Held-out replay `.npz` multi-sensor frame shards (`24` frames), `replay_index.json`, and frozen `evaluation/` benchmark files & plots.
  - `backend/local_artifacts/infera_state.db` — Pre-seeded local SQLite database (`1.5 MB`) used automatically whenever cloud PostgreSQL (`DATABASE_URL`) is unreachable (`DB_FALLBACK_TO_SQLITE=true`).
- **Plug-and-play cloud + offline resilience:** `backend/.env` connects to Neon PostgreSQL when online (with automatic SQLite fallback) and resolves all trained PyTorch multimodal fusion & reconstruction weights locally from `./local_artifacts/catalog` (`WANDB_ENABLED=false`). All core perception, missing-modality reconstruction, uncertainty calibration, and fail-safe abstention run locally on the bundled `v3-grandmaster` ensemble checkpoints.
- **Gemini AI Explanation key (`GEMINI_API_KEY`):** `GEMINI_API_KEY` is intentionally left **blank** in the pushed `backend/.env` because Google automatically revokes API keys committed to public GitHub repositories. Clicking **Generate AI Explanation** works out of the box using INFERA's built-in **Deterministic System Brief** (`grounded_template_v1`). To enable optional live Gemini wording locally, paste your own free Google AI Studio key from [https://aistudio.google.com/apikey](https://aistudio.google.com/apikey) into `backend/.env` (`GEMINI_API_KEY=your-key`) after cloning—never commit that key back to GitHub.

---

## Prerequisites

Install these tools before setting up the project:

1. **Git + Git LFS** ([https://git-lfs.com](https://git-lfs.com)) — **Required** because `model_state.pt` weights (`~184 MB`) exceed GitHub's 100 MB standard file limit and are stored in Git LFS.
   - Verify installation:
     ```bash
     git --version
     git lfs version
     ```
2. **Python 3.10+** (verified on Python 3.14.5) with `pip` and `venv`.
3. **Node.js 18+** and **npm** (verified on Node v24.17.0 / npm 11.13.0).

---

## Quick Start: Download, Install & Run Locally

### 1. Clone the Repository with Git LFS

> **Important:** Do **not** use GitHub's "Download ZIP" button if you want the model binaries—GitHub ZIP archives replace Git LFS files (`*.pt`, `*.db`) with small text pointers. Always clone with Git LFS installed:

```bash
git lfs install
git clone https://github.com/EhsaasBhalla/SpectoV-National-Hackathon.git
cd SpectoV-National-Hackathon
git lfs pull
```

Confirm that `backend/local_artifacts/catalog/versions/v3-grandmaster/model_state.pt` is ~184 MB (not a ~130-byte LFS pointer) and that `backend/.env` is present.

---

### 2. Start the Backend Server (Flask + PyTorch API on `:5000`)

Open **Terminal 1** in the repository root:

#### Windows (PowerShell)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python wsgi.py
```

#### macOS / Linux (bash / zsh)
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python wsgi.py
```

The first startup initializes PyTorch, loads `v3-grandmaster` from `backend/local_artifacts/catalog`, runs startup warmup checks, and binds **`http://127.0.0.1:5000`**.

> **Optional CPU-only PyTorch wheel (smaller download without CUDA):**
> ```bash
> python -m pip install -r requirements-render.txt
> python -m pip install "pytest>=8.0.0,<10.0.0"
> ```

---

### 3. Start the Frontend Server (React + Vite on `:5173`)

Open **Terminal 2** in the repository root:

```bash
cd frontend
npm install
npm run dev
```

Vite starts on **`http://127.0.0.1:5173/`** and automatically proxies all `/api/*` requests to Flask (`http://127.0.0.1:5000`). No `frontend/.env` file is needed for local development.

---

### 4. Open & Test the Application

Navigate to **`http://127.0.0.1:5173/`** in your browser:

1. **Landing (`/`):** Explore system overview and click **Launch Console** / **Sign In**.
2. **Authentication (`/login`):** Click **Sign in as Demo Operator** for instant session access, or use **Create Account** to register and test user persistence.
3. **Live Console (`/overview`):** Run calibrated multimodal inference, inject sensor dropouts (e.g., disconnect RGB camera to verify hard zeroing `α_rgb = 0.000` and reconstructed estimation), inspect the **Plain-Language AI Explanation / Telemetry Glossary / UNSYNCED guide**, and inspect the persisted **Database Run Trail**.
4. **6-Stream Telemetry (`/sensor-monitor`):** Step frame-by-frame or click **Play Drive** across RGB, Thermal IR, LiDAR BEV, Radar, IMU, and GPS streams.
5. **Sensor Profiles (`/profiles`):** Inspect Core-3 vs. Exact-6 contracts, hardware thresholds, and replay drives.
6. **Fault Stress Lab (`/failure-lab`):** Inject blur/rain corruptions or trigger **Total Blackout** to verify safety-first `ABSTAIN` (`H = 1.0000`).
7. **Provenance Audit (`/provenance`):** Inspect `OBSERVED` vs. `INFERRED` vs. `ABSTAINED` evidence buckets and export audit JSON (`Export Audit Packet`).
8. **Recovery Timeline (`/recovery`):** Simulate `MISSING` / `DEGRADED` sensor outages and watch `K = 5`-step hysteresis revalidation playback.
9. **Models & Runtime (`/models`):** Run side-by-side **Shadow Compare** (`v3-grandmaster` vs. `v2-masked-latent`) and verify checkpoint contracts (**Re-verify**).
10. **Evaluation & Contracts (`/evaluation`):** Tune the policy confidence threshold & BOM sensor cost calculator, inspect calibration/stress metrics, and click **Download Audit Report (PDF)** (`/api/v1/report/pdf`).
11. **System Diagnostics (`/diagnostics`):** Verify live API, database, local artifact provider, and model contract health checks, and test the **Dark / Light Theme** toggle in the topbar.

---

## Automated Verification & Test Suites

After installing backend and frontend dependencies, run the complete verification suite:

### Backend Tests & Smoke Verification
```bash
cd backend
python -m pytest tests -v
python scripts/verify_local_boot.py
python scripts/verify_e2e.py
```

### Frontend Unit Tests, Production Build & Security Audit
```bash
cd frontend
npm test -- --run
npm run build
npm run verify:security
```

---

## Environment Configuration Reference (`backend/.env`)

`backend/.env` is already included in the repository with ready-to-run testing configuration:

| Variable | Configured in Pushed `.env` | Purpose |
|---|---|---|
| `INFERA_DEPLOY_PROFILE` | `standard` | Resource budget (`standard` or `render_free` for 512 MB RAM hosts) |
| `DATABASE_URL` | Neon PostgreSQL URL | Primary cloud persistence DB (automatically falls back to `infera_state.db` if offline) |
| `DB_FALLBACK_TO_SQLITE` | `true` | Falls back automatically to `./local_artifacts/infera_state.db` if PostgreSQL is unreachable |
| `WANDB_ENABLED` | `false` | Loads bundled W&B-exported models from `./local_artifacts/catalog` (`true` pulls live from W&B) |
| `WANDB_MODEL_REF` | `v3-grandmaster` | Active model alias/version in catalog (`v3-grandmaster` / `v2-masked-latent`) |
| `LOCAL_ARTIFACT_DIR` | `./local_artifacts/catalog` | Bundled versioned model catalog root |
| `REPLAY_BUNDLE_DIR` | `./local_artifacts/replay_bundle` | Bundled held-out multi-sensor `.npz` replay shards & evaluation reports |
| `AUTH_MODE` | `local_dev` | Allows local operator model actions (`token` enforces `X-Admin-Token` in prod) |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins |
| `GEMINI_API_KEY` | *(blank — set locally)* | Optional Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) for live LLM incident phrasing (`Deterministic System Brief` runs cleanly with no key; omitted from Git for security) |
| `GEMINI_MODEL` | `gemini-flash-lite-latest` | Target Gemini model when `GEMINI_API_KEY` is supplied locally |

---

## Repository Structure

```text
SpectoV/
  .gitattributes                    # Git LFS tracking rules for binary checkpoints & DB (*.pt, *.db, *.npz)
  README.md
  render.yaml                       # Render deployment blueprint (render_free + Vite static web)
  docs/
    ARCHITECTURE.md                 # System contracts, sync rules, & deployment profiles
  notebook/
    INFERA_One_Notebook_Training_Pipeline.ipynb
    INFERA_v2_Masked_Latent_Reconstruction_Pipeline.ipynb
    INFERA_v3_Grandmaster_Architecture_Pipeline.ipynb
  backend/
    .env                            # Pushed runnable testing environment config (Neon Postgres / SQLite fallback + local catalog)
    .env.example                    # Clean configuration template
    wsgi.py                         # WSGI / local development HTTP entry point (:5000)
    requirements.txt                # Complete Python backend & test dependencies
    requirements-render.txt         # CPU-only lightweight dependencies for Render Free (512 MB RAM)
    infera_core/                    # Enums, PyTorch fusion models, health engine, preprocessing, provenance
    app/
      __init__.py                   # Flask app factory, CORS, and ServiceContainer wiring
      config.py                     # Env config + standard/render_free deploy profile switch
      middleware/                   # AUTH_MODE guard + bounded sliding-window admin rate limiter
      routes/                       # Versioned /api/v1 REST blueprints + PDF/AI explainers + error handlers
      db/                           # SQLAlchemy mixins, ORM models, Neon Postgres / SQLite engine & RunStore
      providers/                    # ModelArtifactProvider (Local + W&B)
      services/                     # Verifier, validator, loader, warmup, ModelManager, Replay, Health, Inf, Rec, Eval, Report
    local_artifacts/
      catalog/                      # Bundled v3-grandmaster & v2-masked-latent checkpoints + aliases.json
      replay_bundle/                # Bundled held-out .npz frames & frozen evaluation outputs
      infera_state.db               # Pre-seeded SQLite state database
    scripts/                        # make_dev_bundle.py, pull_wandb_v3.py, verify_local_boot.py, verify_e2e.py
    tests/                          # Unit, DB, service, V3 parity, & Flask API test suites (pytest)
  frontend/
    .env.example                    # Optional frontend API base URL template (zero secrets)
    package.json
    vite.config.js                  # Vite dev proxy (/api -> 127.0.0.1:5000) + Vitest config
    src/
      app/                          # App.jsx & React Router routes
      api/                          # Modular /api/v1 fetch clients (zero VITE_* secrets)
      styles/                       # Vanilla CSS design tokens, base grid, & animations
      utils/                        # Canonical sensor aliases, 8-state health helpers
      state/                        # Shared InferaContext connecting live API & DB state
      components/                   # AppShell, Constellation, IntegrityMeter, ExplainAssistantPanel, etc.
      pages/                        # Landing, Login, Overview, SensorMonitor, Profiles, FailureLab, Provenance, Recovery, Models, Evaluation, Diagnostics
      test/                         # Vitest + React Testing Library UI integration tests
```

---

## Production / Cloud Switches

- **Live Weights & Biases Registry:** Set `WANDB_ENABLED=true`, `WANDB_API_KEY=<your-key>`, `WANDB_ENTITY=<your-entity>`, `WANDB_MODEL_REF=production`, and `WANDB_AUTO_FETCH_ON_START=true` in `backend/.env` or your host secret manager.
- **Neon PostgreSQL:** Replace `DATABASE_URL` with your `postgresql://...` connection string.
- **Render Free (`512 MB RAM`):** See [`render.yaml`](render.yaml) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (`INFERA_DEPLOY_PROFILE=render_free`, `AUTH_MODE=token`, `requirements-render.txt`).
