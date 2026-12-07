"""High-performance transactional repository (RunStore) with single-roundtrip writes and indexed reads."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from sqlalchemy import desc, select, func
from sqlalchemy.orm import selectinload

from app.db.engine import DatabaseEngineManager
from app.db.models import (
    InferenceRunRecord,
    ModelAuditEventRecord,
    ProvenanceRecord,
    RecoverySimulationRecord,
)
from infera_core.enums import (
    AuditAction,
    AuditStatus,
    DecisionType,
    InferenceMode,
    ProvenanceStatus,
    SupportTier,
    UncertaintyBand,
)


class RunStore:
    """Repository managing persisted inference runs, provenance trails, recovery clips, and audit events."""

    def __init__(self, db_manager: DatabaseEngineManager, retention_limit: int = 500):
        self.db = db_manager
        self.retention_limit = max(10, int(retention_limit))

    def save_inference_run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Persist inference run + 6 per-class provenance rows in one atomic transaction."""
        scene_state: Dict[str, Dict[str, Any]] = payload["scene_state"]
        sensor_status: Dict[str, Dict[str, Any]] = payload["sensor_status"]
        gate_weights = {s: v.get("gate_weight", 0.0) for s, v in sensor_status.items()}

        epistemic_blob = {
            "descriptors": payload.get("descriptors"),
            "reconstruction": payload.get("reconstruction"),
            "revalidation": payload.get("revalidation"),
            "situation_summary": payload.get("situation_summary"),
        }
        has_epistemic = any(v is not None for v in epistemic_blob.values())
        baseline_raw = payload.get("baseline")
        stored_baseline_field = (
            {"__baseline__": baseline_raw, "__epistemic__": epistemic_blob}
            if has_epistemic
            else baseline_raw
        )

        run_row = InferenceRunRecord(
            run_id=str(payload["run_id"]),
            domain_id=str(payload.get("domain_id") or "cmht"),
            drive_id=str(payload["drive_id"]),
            sample_id=str(payload["sample_id"]),
            sample_timestamp=float(payload.get("timestamp", 0.0)),
            model_ref=str(payload["model_ref"]),
            calibration_ref=str(payload["calibration_ref"]),
            decision=DecisionType(str(payload["decision"])),
            abstain_reason=payload.get("abstain_reason"),
            support_tier=SupportTier(str(payload["support_tier"])),
            mode=InferenceMode(str(payload.get("mode", InferenceMode.ACCURACY_FIRST.value))),
            uncertainty_score=float(payload.get("uncertainty_score", 0.0)),
            latency_ms=float(payload.get("latency_ms", 0.0)),
            requested_mask_json=dict(payload.get("requested_availability_mask", {})),
            corruption_preset_json=dict(payload.get("corruption_preset", {})),
            scene_state_json=scene_state,
            sensor_status_json=sensor_status,
            baseline_snapshot_json=stored_baseline_field,
        )

        prov_rows = [
            ProvenanceRecord(
                run_id=str(payload["run_id"]),
                field_name=cname,
                count_bucket=str(cval["count_bucket"]),
                presence_prob=cval.get("presence_prob"),
                bucket_probs_json=dict(cval.get("bucket_probs", {})),
                provenance_status=ProvenanceStatus(str(cval["status"])),
                uncertainty_band=UncertaintyBand(str(cval["uncertainty"])),
                uncertainty_score=float(cval["uncertainty_score"]),
                sources_json=list(cval.get("sources", [])),
                gate_weights_json=gate_weights,
            )
            for cname, cval in scene_state.items()
        ]

        with self.db.session() as sess:
            sess.add(run_row)
            sess.flush()
            sess.add_all(prov_rows)
            self._enforce_run_retention(sess)

        return payload

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        """O(log N) unique-indexed run lookup excluding soft-deleted rows."""
        with self.db.session() as sess:
            row = sess.scalar(
                select(InferenceRunRecord).where(
                    InferenceRunRecord.run_id == run_id,
                    InferenceRunRecord.deleted_at.is_(None),
                )
            )
            return self._serialize_run(row) if row is not None else None

    def get_provenance(self, run_id: str) -> Optional[Dict[str, Any]]:
        """O(log N) lookup of ordered field provenance records for a run."""
        with self.db.session() as sess:
            run_row = sess.scalar(
                select(InferenceRunRecord)
                .options(selectinload(InferenceRunRecord.provenance_items))
                .where(
                    InferenceRunRecord.run_id == run_id,
                    InferenceRunRecord.deleted_at.is_(None),
                )
            )
            if run_row is None:
                return None
            fields = [
                {
                    "field": p.field_name,
                    "value": p.count_bucket,
                    "presence_prob": p.presence_prob,
                    "bucket_probs": p.bucket_probs_json,
                    "status": p.provenance_status.value,
                    "information_state": (run_row.scene_state_json or {})
                    .get(p.field_name, {})
                    .get(
                        "information_state",
                        "UNCERTAIN" if p.provenance_status.value == "ABSTAINED" else "INFERRED",
                    ),
                    "uncertainty": p.uncertainty_band.value,
                    "uncertainty_score": p.uncertainty_score,
                    "sources": p.sources_json,
                    "gate_weights": p.gate_weights_json,
                }
                for p in run_row.provenance_items
            ]
            _, epistemic_blob = self._unpack_baseline_and_epistemic(run_row.baseline_snapshot_json)
            prov_payload: Dict[str, Any] = {
                "run_id": run_row.run_id,
                "domain_id": getattr(run_row, "domain_id", "cmht"),
                "sample_id": run_row.sample_id,
                "drive_id": run_row.drive_id,
                "timestamp": run_row.sample_timestamp,
                "model_ref": run_row.model_ref,
                "calibration_ref": run_row.calibration_ref,
                "decision": run_row.decision.value,
                "abstain_reason": run_row.abstain_reason,
                "uncertainty_score": run_row.uncertainty_score,
                "support_tier": run_row.support_tier.value,
                "sensor_status": run_row.sensor_status_json,
                "fields": fields,
            }
            for k in ("reconstruction", "revalidation", "situation_summary"):
                if epistemic_blob.get(k) is not None:
                    prov_payload[k] = epistemic_blob[k]
            return prov_payload

    def list_runs(
        self,
        drive_id: Optional[str] = None,
        sample_id: Optional[str] = None,
        decision: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Indexed, paginated run history lookup."""
        stmt = select(InferenceRunRecord).where(InferenceRunRecord.deleted_at.is_(None))
        if drive_id:
            stmt = stmt.where(InferenceRunRecord.drive_id == drive_id)
        if sample_id:
            stmt = stmt.where(InferenceRunRecord.sample_id == sample_id)
        if decision:
            try:
                dec_enum = DecisionType(str(decision).strip().upper())
                stmt = stmt.where(InferenceRunRecord.decision == dec_enum)
            except ValueError:
                return []
        stmt = stmt.order_by(desc(InferenceRunRecord.created_at)).limit(min(limit, 200)).offset(max(offset, 0))
        with self.db.session() as sess:
            rows = sess.scalars(stmt).all()
            return [self._serialize_run(r) for r in rows]

    def save_recovery_simulation(self, sim_payload: Dict[str, Any]) -> Dict[str, Any]:
        rec = RecoverySimulationRecord(
            sim_id=str(sim_payload["sim_id"]),
            domain_id=str(sim_payload.get("domain_id") or "cmht"),
            clip_drive_id=str(sim_payload["clip_drive_id"]),
            faulty_sensor=str(sim_payload["faulty_sensor"]),
            fault_mode=str(sim_payload["fault_mode"]),
            outage_start=int(sim_payload["outage_start"]),
            outage_end=int(sim_payload["outage_end"]),
            n_steps=int(sim_payload["n_steps"]),
            recovered_steps=sim_payload.get("recovered_steps"),
            model_ref=str(sim_payload["model_ref"]),
            latency_ms=float(sim_payload.get("total_latency_ms", 0.0)),
            steps_json=list(sim_payload.get("steps", [])),
        )
        with self.db.session() as sess:
            sess.add(rec)
        return sim_payload

    @staticmethod
    def _serialize_recovery_record(row: RecoverySimulationRecord) -> Dict[str, Any]:
        return {
            "sim_id": row.sim_id,
            "domain_id": getattr(row, "domain_id", "cmht"),
            "clip_drive_id": row.clip_drive_id,
            "faulty_sensor": row.faulty_sensor.value if isinstance(row.faulty_sensor, Enum) else str(row.faulty_sensor),
            "fault_mode": row.fault_mode,
            "outage_start": row.outage_start,
            "outage_end": row.outage_end,
            "n_steps": row.n_steps,
            "recovered_steps": row.recovered_steps,
            "model_ref": row.model_ref,
            "total_latency_ms": row.latency_ms,
            "steps": row.steps_json,
            "created_at": row.created_at.isoformat(),
        }

    def get_recovery_simulation(self, sim_id: str) -> Optional[Dict[str, Any]]:
        with self.db.session() as sess:
            row = sess.scalar(select(RecoverySimulationRecord).where(RecoverySimulationRecord.sim_id == sim_id))
            return self._serialize_recovery_record(row) if row is not None else None

    def list_recovery_simulations(self, limit: int = 10) -> List[Dict[str, Any]]:
        stmt = select(RecoverySimulationRecord).order_by(desc(RecoverySimulationRecord.created_at)).limit(min(limit, 100))
        with self.db.session() as sess:
            rows = sess.scalars(stmt).all()
            return [self._serialize_recovery_record(r) for r in rows]

    def record_model_audit(self, event: Dict[str, Any]) -> None:
        raw_action = str(event.get("action", AuditAction.ACTIVATE.value))
        raw_status = str(event.get("status", AuditStatus.ACTIVATED.value))
        rec = ModelAuditEventRecord(
            action=AuditAction(raw_action),
            actor=str(event.get("actor", "system")),
            artifact_name=str(event.get("artifact_name", "")),
            reference=str(event.get("reference", "")),
            version=event.get("version"),
            status=AuditStatus(raw_status),
            source_kind=str(event.get("source_kind", "unknown")),
            detail=str(event.get("detail", "")),
        )
        with self.db.session() as sess:
            sess.add(rec)

    def list_model_audit(self, limit: int = 50) -> List[Dict[str, Any]]:
        stmt = select(ModelAuditEventRecord).order_by(desc(ModelAuditEventRecord.created_at)).limit(min(limit, 200))
        with self.db.session() as sess:
            return [row.to_dict() for row in sess.scalars(stmt).all()]

    def _enforce_run_retention(self, sess) -> None:
        total = int(sess.scalar(select(func.count(InferenceRunRecord.id)).where(InferenceRunRecord.deleted_at.is_(None))) or 0)
        excess = total - self.retention_limit
        if excess <= 0:
            return
        oldest_rows = sess.execute(
            select(InferenceRunRecord.id, InferenceRunRecord.run_id)
            .where(InferenceRunRecord.deleted_at.is_(None))
            .order_by(InferenceRunRecord.created_at.asc())
            .limit(excess)
        ).all()
        if oldest_rows:
            old_ids = [r[0] for r in oldest_rows]
            old_run_ids = [r[1] for r in oldest_rows]
            sess.query(ProvenanceRecord).filter(ProvenanceRecord.run_id.in_(old_run_ids)).delete(synchronize_session=False)
            sess.query(InferenceRunRecord).filter(InferenceRunRecord.id.in_(old_ids)).delete(synchronize_session=False)

    @staticmethod
    def _unpack_baseline_and_epistemic(raw_blob: Any) -> tuple[Any, Dict[str, Any]]:
        if isinstance(raw_blob, dict) and "__epistemic__" in raw_blob:
            ep = raw_blob.get("__epistemic__")
            return raw_blob.get("__baseline__"), dict(ep) if isinstance(ep, dict) else {}
        return raw_blob, {}

    @classmethod
    def _serialize_run(cls, row: InferenceRunRecord) -> Dict[str, Any]:
        baseline_clean, epistemic_blob = cls._unpack_baseline_and_epistemic(row.baseline_snapshot_json)
        out: Dict[str, Any] = {
            "run_id": row.run_id,
            "domain_id": getattr(row, "domain_id", "cmht"),
            "drive_id": row.drive_id,
            "sample_id": row.sample_id,
            "timestamp": row.sample_timestamp,
            "model_ref": row.model_ref,
            "calibration_ref": row.calibration_ref,
            "decision": row.decision.value,
            "abstain_reason": row.abstain_reason,
            "support_tier": row.support_tier.value,
            "mode": row.mode.value,
            "uncertainty_score": row.uncertainty_score,
            "latency_ms": row.latency_ms,
            "requested_availability_mask": row.requested_mask_json,
            "corruption_preset": row.corruption_preset_json,
            "scene_state": row.scene_state_json,
            "sensor_status": row.sensor_status_json,
            "baseline": baseline_clean,
            "created_at": row.created_at.isoformat(),
        }
        for k in ("descriptors", "reconstruction", "revalidation", "situation_summary"):
            if epistemic_blob.get(k) is not None:
                out[k] = epistemic_blob[k]
        return out
