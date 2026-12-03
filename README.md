# INFERA — Adaptive Multimodal Intelligence for Missing-Sensor Reconstruction

- **Project:** INFERA
- **Challenge:** SenseFusion — SNH-AI-04
- **Tagline:** *Perception Beyond Sensor Failure.*

---

## Repository Structure

* [`notebook/INFERA_One_Notebook_Training_Pipeline.ipynb`](notebook/INFERA_One_Notebook_Training_Pipeline.ipynb) — Single resumable Kaggle training, calibration, stress-test, and export pipeline (`Section 00`–`14`) outputting `model_export/`, `evaluation/`, and `replay_bundle/`.
* [`backend/`](backend/README.md) — Shared PyTorch/sensor-health core (`infera_core/`), W&B & local artifact providers, SHA-256 contract verification, warmup smoke tests, and thread-safe `ModelManager` with offline fallback and rollback.
* Engineering Specifications:
  1. [`00_MASTER_IMPLEMENTATION_PROMPT.md`](00_MASTER_IMPLEMENTATION_PROMPT.md) — Engineering brief, roles, and requirements.
  2. [`01_SYSTEM_ARCHITECTURE_AND_REQUIREMENTS.md`](01_SYSTEM_ARCHITECTURE_AND_REQUIREMENTS.md) — Architecture, synchronization contract, provenance, abstention, and recovery rules.
  3. [`02_DATASET_SELECTION_AND_AUDIT.md`](02_DATASET_SELECTION_AND_AUDIT.md) — Dataset selection (`CMHT`, optional `RADIATE`, `DENSE`, `MAVD`) and audit rules.
  4. [`03_SINGLE_KAGGLE_NOTEBOOK_PIPELINE.md`](03_SINGLE_KAGGLE_NOTEBOOK_PIPELINE.md) — Notebook stage map, durable state, and W&B artifacts.
  5. [`04_TRAINING_EVALUATION_AND_EXPERIMENTS.md`](04_TRAINING_EVALUATION_AND_EXPERIMENTS.md) — Targets, splits, calibration, abstention, and evaluation metrics.
  6. [`05_BACKEND_FRONTEND_WANDB_MODEL_DELIVERY.md`](05_BACKEND_FRONTEND_WANDB_MODEL_DELIVERY.md) — Artifact delivery, Flask endpoints, React dashboard specification, and switch/rollback tests.
  7. [`06_MASTER_PROMPT_FOR_IMPLEMENTATION.md`](06_MASTER_PROMPT_FOR_IMPLEMENTATION.md) — Execution rules, coding standards, and delivery checklist.

---

## Backend Quickstart (Local Fixture & Tests)

```bash
python -m pip install -r backend/requirements.txt
cp backend/.env.example backend/.env
python backend/scripts/make_dev_bundle.py
python backend/scripts/verify_local_boot.py
python -m pytest backend/tests -v
```

---

## Credential & Secret Handling

Store `WANDB_API_KEY` only in Kaggle **Add-ons → Secrets** (`WANDB_API_KEY`) for training and in the backend host's secret manager or a git-ignored `backend/.env` file for inference. Never hard-code, print, log, or commit any API key in `.md`, `.py`, `.ipynb`, `.json`, `.env.example`, or frontend `VITE_*` variables. If a key is ever committed to a public repository or exposed in a public artifact, rotate it immediately.
