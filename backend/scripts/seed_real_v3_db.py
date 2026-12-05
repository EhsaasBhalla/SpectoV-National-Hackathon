"""Purge stale/synthetic DB rows and populate active + fallback DBs strictly with real V3 inference & recovery runs."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import sys
from typing import Any, Dict

from sqlalchemy import delete

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app import create_app
from app.config import DatabaseSettings, load_settings
from app.db.engine import DatabaseEngineManager
from app.db.models import (
    InferenceRunRecord,
    ModelAuditEventRecord,
    ProvenanceRecord,
    RecoverySimulationRecord,
    UserAccountRecord,
    UserSessionRecord,
)
from app.services.auth_service import DEMO_USER_EMAIL


def _purge_database(db_mgr: DatabaseEngineManager) -> None:
    """Remove all synthetic/stale operational runs, simulations, audit events, sessions, and non-demo users."""
    with db_mgr.session() as sess:
        sess.execute(delete(ProvenanceRecord))
        sess.execute(delete(InferenceRunRecord))
        sess.execute(delete(RecoverySimulationRecord))
        sess.execute(delete(ModelAuditEventRecord))
        sess.execute(delete(UserSessionRecord))
        sess.execute(
            delete(UserAccountRecord).where(
                (UserAccountRecord.is_demo.is_(False)) & (UserAccountRecord.email != DEMO_USER_EMAIL)
            )
        )


def _populate_real_v3_runs(cfg, label: str) -> Dict[str, Any]:
    """Boot real V3 runtime against target DB, purge stale data, and execute authentic replay runs."""
    pre_db = DatabaseEngineManager(cfg.database, cfg.budget)
    pre_mode = pre_db.initialize()
    _purge_database(pre_db)
    pre_db.dispose()

    app = create_app(settings=cfg, auto_init_model=True)
    container = app.extensions["infera"]
    try:
        samples = container.replay_service.list_samples(limit=24).get("samples", [])
        if not samples:
            raise RuntimeError("Replay bundle contains zero real samples; cannot seed real V3 runs.")
        pack = container.model_manager.get_active_bundle().domain_pack

        sample_ids = [s["sample_id"] for s in samples]
        pick = lambda idx: sample_ids[min(idx, len(sample_ids) - 1)]

        scenarios = [
            {"sid": pick(0), "failure_mask": None, "corruption": None, "compare": False},
            {"sid": pick(4), "failure_mask": {"rgb": True}, "corruption": None, "compare": True},
            {
                "sid": pick(8),
                "failure_mask": None,
                "corruption": {"thermal": {"type": "noise", "severity": 3}},
                "compare": True,
            },
            {"sid": pick(12), "failure_mask": {"rgb": True, "thermal": True}, "corruption": None, "compare": True},
            {
                "sid": pick(16),
                "failure_mask": None,
                "corruption": {"lidar": {"type": "jitter", "severity": 2}},
                "compare": True,
            },
            {
                "sid": pick(20),
                "failure_mask": {s: True for s in pack.sensor_order},
                "corruption": None,
                "compare": True,
            },
        ]

        recorded_runs = []
        for idx, sc in enumerate(scenarios):
            res = container.inference_service.run_inference(
                sample_id=sc["sid"],
                failure_mask=sc["failure_mask"],
                corruption_preset=sc["corruption"],
                compare_baseline=sc["compare"],
                session_key=f"v3_seed_{idx}",
                seed=42 + idx,
                persist=True,
            )
            recorded_runs.append((res["run_id"], res["decision"], res["support_tier"], round(res["uncertainty_score"], 4)))

        sim_configs = [
            {"faulty_sensor": "rgb", "fault_mode": "MISSING", "outage_start": 1, "outage_end": 4, "max_steps": 14},
            {"faulty_sensor": "thermal", "fault_mode": "DEGRADED", "outage_start": 2, "outage_end": 5, "max_steps": 15},
        ]
        recorded_sims = []
        for idx, sc in enumerate(sim_configs):
            sim = container.recovery_service.simulate(
                faulty_sensor=sc["faulty_sensor"],
                fault_mode=sc["fault_mode"],
                outage_start=sc["outage_start"],
                outage_end=sc["outage_end"],
                max_steps=sc["max_steps"],
                seed=100 + idx,
                persist=True,
            )
            recorded_sims.append((sim["sim_id"], sim["faulty_sensor"], sim["recovered_steps"]))

        return {
            "target": label,
            "db_mode": container.db_manager.health_check().get("mode") or pre_mode,
            "active_model": container.model_manager.get_active_bundle().model_ref,
            "runs": recorded_runs,
            "sims": recorded_sims,
        }
    finally:
        container.db_manager.dispose()


def main() -> None:
    base_cfg = load_settings(BACKEND_ROOT, load_env_file=True)

    # 1. Clean & seed active configured database (Neon PostgreSQL when configured)
    active_summary = _populate_real_v3_runs(base_cfg, label="active_db")
    print(f"[SEED] {active_summary['target']} ({active_summary['db_mode']}) | model={active_summary['active_model']}")
    for r in active_summary["runs"]:
        print(f"  run: {r}")
    for s in active_summary["sims"]:
        print(f"  sim: {s}")

    # 2. Also clean & sync local SQLite fallback DB if active DB wasn't already that exact SQLite file
    sqlite_path = base_cfg.database.fallback_sqlite_path
    sqlite_url = f"sqlite:///{sqlite_path.as_posix()}"
    if base_cfg.database.url != sqlite_url:
        sqlite_cfg = dataclasses.replace(
            base_cfg,
            database=DatabaseSettings(
                url=sqlite_url,
                fallback_to_sqlite=True,
                fallback_sqlite_path=sqlite_path,
            ),
        )
        fb_summary = _populate_real_v3_runs(sqlite_cfg, label="sqlite_fallback_db")
        print(f"[SEED] {fb_summary['target']} ({fb_summary['db_mode']}) | model={fb_summary['active_model']} | runs={len(fb_summary['runs'])} sims={len(fb_summary['sims'])}")


if __name__ == "__main__":
    main()
