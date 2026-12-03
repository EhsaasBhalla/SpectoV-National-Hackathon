# INFERA — Adaptive Multimodal Intelligence for Missing-Sensor Reconstruction

- **Challenge:** SenseFusion — SNH-AI-04
- **Tagline:** *Perception Beyond Sensor Failure.*

INFERA detects sensor degradation and synchronization failures (`MISSING`, `DEGRADED`, `STALE`, `MALFORMED`, `UNSYNCED`, `RECOVERING`), fuses remaining reliable evidence with hard-masked learned gates, separates **OBSERVED** telemetry from **INFERRED** estimates, calibrates scene uncertainty, and explicitly **ABSTAINs** when evidence is insufficient.

---

## Repository Structure

```text
E:\SpectoV\
  README.md
  docs/
    ARCHITECTURE.md                 # System contract, sync rules, & deployment profiles
  notebook/
    INFERA_One_Notebook_Training_Pipeline.ipynb
  backend/
    wsgi.py                         # WSGI / local development HTTP entry point
    infera_core/                    # Enums, PyTorch fusion models, health engine, preprocessing, provenance
    app/
      __init__.py                   # Flask app factory, CORS, and ServiceContainer wiring
      config.py                     # Env config + standard/render_free deploy profile switch
      middleware/                   # AUTH_MODE guard + bounded sliding-window admin rate limiter
      routes/                       # Versioned /api/v1 REST blueprints + error handlers
      db/                           # SQLAlchemy mixins, enums, ORM models, Neon Postgres / SQLite engine & RunStore
      providers/                    # ModelArtifactProvider (W&B + local)
      services/                     # Verifier, validator, loader, warmup, ModelManager, Replay, Health, Inf, Rec, Eval
    scripts/                        # Local dev bundle generator & startup checks
    tests/                          # Unit, DB, service, & Flask API test suites (pytest)
    requirements.txt                # Standard dependencies
    requirements-render.txt         # CPU-only lightweight dependencies for Render Free (512 MB)
  frontend/
    src/
      app/                          # App.jsx & React Router v7 routes
      api/                          # Modular /api/v1 fetch clients (zero VITE_* secrets)
      styles/                       # Vanilla CSS obsidian design tokens, base grid, & animations
      utils/                        # Canonical sensor aliases, 8-state health helpers
      state/                        # Shared InferaContext connecting live API & DB state
      components/                   # AppShell, Constellation, IntegrityMeter, GateAllocationPanel, ProvenanceTable, etc.
      pages/                        # Landing, Login, Overview, SensorMonitor, Profiles, FailureLab, Provenance, Recovery, Models, Eval, Diagnostics
      test/                         # Vitest + React Testing Library UI integration tests
```

---

## Local Setup & Verification

### Backend (Flask + Neon PostgreSQL / SQLite)

```bash
cd backend
python -m pip install -r requirements.txt
cp .env.example .env

# Generate local dev model_export/ and replay_bundle/ into git-ignored local_artifacts/
python scripts/make_dev_bundle.py

# Verify local boot, standard/render_free profiles, DB fallback, & W&B offline fallback
python scripts/verify_local_boot.py

# Run complete E2E stack verification (use --wandb once Kaggle artifact is published)
python scripts/verify_e2e.py

# Run complete unit + DB + service + HTTP API test suites
python -m pytest tests -v

# Start local API server (http://127.0.0.1:5000)
python wsgi.py
```

### Frontend (React + Vite JS + Vanilla CSS Modules)

```bash
cd frontend
npm install
npm run test
npm run build
npm run verify:security

# Start Vite dev server (http://127.0.0.1:5173, proxies /api/* to Flask :5000)
npm run dev
```

### Live W&B Artifact & Render Free Switches
- **W&B Connection:** Once your Kaggle notebook publishes `infera-model`, set `WANDB_ENABLED=true`, `WANDB_ENTITY=<your-entity>`, `WANDB_MODEL_REF=production` (or `candidate`), and `WANDB_AUTO_FETCH_ON_START=true` in `backend/.env` or your host environment. Run `python backend/scripts/verify_e2e.py --wandb` to verify live download/checksum/warmup before serving.
- **Render Free (`512 MB RAM`):** Set `INFERA_DEPLOY_PROFILE=render_free` and install `pip install -r backend/requirements-render.txt`. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for profile parameters.

---

## Credential & Secret Handling

Store `WANDB_API_KEY` only in Kaggle **Add-ons → Secrets** for notebook training, and store `WANDB_API_KEY`, `DATABASE_URL` (Neon PostgreSQL), and `ADMIN_API_TOKEN` only in your host's secret manager or git-ignored `backend/.env`. Never hard-code or commit any credential in source files, notebooks, `.env.example`, or frontend `VITE_*` variables.
