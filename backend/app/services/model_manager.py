"""Thread-safe model registry manager supporting validation, atomic hot-swap, fallback, and rollback."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import gc
import logging
import threading
from typing import Any, Dict, List, Optional, Union

import torch

from app.config import AppSettings
from app.db.repository import RunStore
from app.providers.base import (
    ArtifactRefRejectedError,
    ArtifactResolutionError,
    ModelArtifactProvider,
    ResolvedArtifact,
)
from app.services.artifact_verifier import ArtifactVerifier
from app.services.contract_validator import ModelContractValidator
from app.services.model_loader import LoadedModelBundle, ModelLoader
from app.services.warmup_service import ModelWarmupService
from infera_core.enums import AuditAction, AuditStatus, DeployProfile
from infera_core.models import InferaEnsembleWrapper

logger = logging.getLogger(__name__)


class RollbackUnavailableError(RuntimeError):
    """Raised when rollback is requested with no prior active bundle in history."""


class ModelManager:
    """
    Coordinates end-to-end safe artifact retrieval, verification, warmup,
    atomic pointer swapping, offline local fallback, and version rollback.
    """

    def __init__(
        self,
        settings: AppSettings,
        primary_provider: ModelArtifactProvider,
        fallback_provider: Optional[ModelArtifactProvider] = None,
        verifier: Optional[ArtifactVerifier] = None,
        validator: Optional[ModelContractValidator] = None,
        loader: Optional[ModelLoader] = None,
        warmup: Optional[ModelWarmupService] = None,
        run_store: Optional[RunStore] = None,
    ):
        self.settings = settings
        self.primary_provider = primary_provider
        self.fallback_provider = fallback_provider
        self.verifier = verifier or ArtifactVerifier()
        self.validator = validator or ModelContractValidator()
        self.loader = loader or ModelLoader()
        self.warmup = warmup or ModelWarmupService()
        self.run_store = run_store

        if self.settings.budget.torch_num_threads > 0:
            try:
                torch.set_num_threads(self.settings.budget.torch_num_threads)
            except RuntimeError:
                pass

        self._lock = threading.RLock()
        self._active_bundle: Optional[LoadedModelBundle] = None
        self._history: List[Union[LoadedModelBundle, ResolvedArtifact]] = []
        self._max_history = 3
        self._model_source: str = "degraded_unloaded"
        self._last_error: Optional[str] = None
        self._audit_log: List[Dict[str, Any]] = []

    def initialize(self) -> Optional[LoadedModelBundle]:
        """
        Load startup model safely without crashing the process if W&B is unreachable or missing keys.

        Fallback order on primary failure when fallback_enabled=True:
        1) Validated previously cached W&B artifacts under MODEL_LOCAL_CACHE
        2) Local fallback provider (LOCAL_ARTIFACT_DIR)
        3) Non-crashing degraded standby (is_ready() == False)
        """
        artifact_name = self.settings.wandb.artifact_name
        ref = self.settings.wandb.model_ref

        if self.settings.wandb.enabled and not self.settings.wandb.auto_fetch_on_start:
            if self.fallback_provider is not None:
                try:
                    return self._activate_from_provider(
                        self.fallback_provider, artifact_name, ref, source_override="local_fallback", actor="startup"
                    )
                except Exception as exc:
                    return self._enter_degraded_standby(
                        f"W&B auto-fetch disabled and local fallback unavailable ({exc})."
                    )
            return self._enter_degraded_standby("W&B auto-fetch disabled and no local fallback configured.")

        try:
            return self._activate_from_provider(self.primary_provider, artifact_name, ref, actor="startup")
        except Exception as primary_exc:
            if self.settings.wandb.fallback_enabled:
                # 1) Check previously cached W&B artifacts under MODEL_LOCAL_CACHE first
                cached_fn = getattr(self.primary_provider, "list_cached_artifacts", None)
                if callable(cached_fn):
                    for cached_resolved in cached_fn(artifact_name):
                        try:
                            bundle = self._activate_resolved(
                                cached_resolved, source_override="local_fallback", actor="startup_cache_fallback"
                            )
                            with self._lock:
                                self._last_error = f"Primary provider unavailable ({primary_exc}); running cached local_fallback."
                            return bundle
                        except Exception:
                            continue

                # 2) Fall back to explicit local artifact provider (LOCAL_ARTIFACT_DIR)
                if self.fallback_provider is not None:
                    try:
                        bundle = self._activate_from_provider(
                            self.fallback_provider,
                            artifact_name,
                            ref,
                            source_override="local_fallback",
                            actor="startup_fallback",
                        )
                        with self._lock:
                            self._last_error = f"Primary provider unavailable ({primary_exc}); running local_fallback."
                        return bundle
                    except Exception as fb_exc:
                        return self._enter_degraded_standby(
                            f"Primary ({primary_exc}) and local fallback ({fb_exc}) both unavailable."
                        )

            return self._enter_degraded_standby(f"Model initialization failed without crash: {primary_exc}")

    def _enter_degraded_standby(self, reason: str) -> None:
        with self._lock:
            self._active_bundle = None
            self._model_source = "degraded_unloaded"
            self._last_error = reason
            self._record_audit(
                action=AuditAction.STARTUP_DEGRADED.value,
                actor="system",
                artifact_name=self.settings.wandb.artifact_name,
                reference=self.settings.wandb.model_ref,
                version=None,
                status=AuditStatus.DEGRADED_UNLOADED.value,
                source_kind="degraded_unloaded",
                detail=reason,
            )
        return None

    def activate(self, artifact_name: str, reference: str, actor: str = "admin") -> LoadedModelBundle:
        """Resolve, verify, warmup, and atomically swap an approved artifact version or alias."""
        try:
            return self._activate_from_provider(self.primary_provider, artifact_name, reference, actor=actor)
        except Exception as exc:
            with self._lock:
                self._record_audit(
                    action=AuditAction.ACTIVATE_REJECTED.value,
                    actor=actor,
                    artifact_name=artifact_name,
                    reference=reference,
                    version=None,
                    status=AuditStatus.REJECTED.value,
                    source_kind="none",
                    detail=str(exc),
                )
            raise

    def refresh(self, actor: str = "admin") -> LoadedModelBundle:
        """Refresh the currently configured default artifact reference cleanly."""
        return self.activate(self.settings.wandb.artifact_name, self.settings.wandb.model_ref, actor=actor)

    def rollback(self, actor: str = "admin") -> LoadedModelBundle:
        """
        Restore the preceding validated model bundle.

        - Under ``standard`` profile: O(1) instant atomic swap from in-memory history.
        - Under ``render_free`` profile: clears the active bundle and runs ``gc.collect()``
          before reloading the preceding verified artifact from disk to keep RSS bounded.
        """
        with self._lock:
            if not self._history:
                raise RollbackUnavailableError("No previous known-good model bundle is available for rollback.")
            target_entry = self._history.pop()
            prev = self._active_bundle
            prev_ref = prev.model_ref if prev else "none"

            if isinstance(target_entry, LoadedModelBundle):
                target = target_entry
            else:
                self._active_bundle = None
                del prev
                gc.collect()
                try:
                    self.verifier.verify(target_entry.path)
                    self.validator.validate(target_entry.path)
                    target = self.loader.load(target_entry)
                    self.warmup.warmup_and_verify(target)
                except Exception as exc:
                    self._model_source = "degraded_unloaded"
                    self._last_error = f"Rollback reload failed cleanly without crash: {exc}"
                    self._record_audit(
                        action=AuditAction.ACTIVATE_REJECTED.value,
                        actor=actor,
                        artifact_name=target_entry.artifact_name,
                        reference=target_entry.reference,
                        version=target_entry.version,
                        status=AuditStatus.REJECTED.value,
                        source_kind=target_entry.source_kind,
                        detail=self._last_error,
                    )
                    raise

            self._active_bundle = target
            self._model_source = target.resolved.source_kind
            self._last_error = None
            self._record_audit(
                action=AuditAction.ROLLBACK.value,
                actor=actor,
                artifact_name=target.resolved.artifact_name,
                reference=target.resolved.reference,
                version=target.resolved.version,
                status=AuditStatus.ACTIVATED.value,
                source_kind=target.resolved.source_kind,
                detail=f"Rolled back from {prev_ref} to {target.model_ref}",
            )
            return target

    def get_active_bundle(self) -> Optional[LoadedModelBundle]:
        with self._lock:
            return self._active_bundle

    def get_model_source(self) -> str:
        with self._lock:
            return self._model_source

    def get_last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def is_ready(self) -> bool:
        with self._lock:
            return self._active_bundle is not None

    def get_audit_log(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._audit_log)

    def record_security_audit(self, actor: str, reference: str, detail: str) -> None:
        """Public hook for auth/middleware layers to record rejected administrative attempts."""
        with self._lock:
            self._record_audit(
                action=AuditAction.ACTIVATE_REJECTED.value,
                actor=actor,
                artifact_name=self.settings.wandb.artifact_name,
                reference=reference,
                version=None,
                status=AuditStatus.REJECTED.value,
                source_kind="auth_guard",
                detail=detail,
            )

    def list_models(self) -> Dict[str, Any]:
        """Return approved candidate catalog plus active/rollback metadata without exposing secrets."""
        active = self.get_active_bundle()
        models = self.primary_provider.list_allowed_models()
        if not models and self.fallback_provider is not None:
            models = self.fallback_provider.list_allowed_models()

        enriched = []
        for entry in models:
            item = dict(entry)
            is_act = bool(
                active is not None
                and item.get("artifact_name") == active.resolved.artifact_name
                and (
                    item.get("version") == active.resolved.version
                    or item.get("reference") == active.resolved.reference
                )
            )
            item["active"] = is_act
            item["is_active"] = is_act
            enriched.append(item)

        with self._lock:
            can_rollback = len(self._history) > 0
            source = self._model_source
            last_err = self._last_error

        return {
            "active_model": self.get_active_metadata(),
            "models": enriched,
            "model_source": source,
            "can_rollback": can_rollback,
            "deploy_profile": self.settings.budget.profile.value,
            "rollback_mode": "in_memory" if self.settings.budget.keep_live_rollback_in_memory else "lazy_reload",
            "last_error": last_err,
        }

    def get_active_metadata(self) -> Optional[Dict[str, Any]]:
        bundle = self.get_active_bundle()
        if bundle is None:
            return None
        is_ensemble = isinstance(bundle.model, InferaEnsembleWrapper) or (
            bundle.model_config.get("architecture") == "InferaEnsembleWrapper"
        )
        runtime_note = (
            "InferaEnsembleWrapper runs sequential member forward passes with bounded threads under render_free."
            if (is_ensemble and self.settings.budget.profile == DeployProfile.RENDER_FREE)
            else None
        )
        return {
            "artifact_name": bundle.resolved.artifact_name,
            "reference": bundle.resolved.reference,
            "version": bundle.resolved.version,
            "digest": bundle.resolved.digest,
            "aliases": list(bundle.resolved.aliases),
            "model_ref": bundle.model_ref,
            "calibration_ref": bundle.calibration_ref,
            "model_source": bundle.resolved.source_kind,
            "loaded_at_utc": bundle.loaded_at_utc,
            "architecture": bundle.model_config.get("architecture"),
            "task": bundle.model_contract.get("task"),
            "dataset_profiles": bundle.model_contract.get("dataset_profiles", []),
            "supported_modalities": bundle.model_contract.get("sensor_order", []),
            "domain_id": bundle.domain_id,
            "contract_version": bundle.model_contract.get("contract_version"),
            "preprocess_version": bundle.model_contract.get("preprocess_version"),
            "calibration_version": bundle.model_contract.get("calibration_version"),
            "deploy_profile": self.settings.budget.profile.value,
            "runtime_note": runtime_note,
            "evaluation_summary": bundle.metrics_summary,
        }

    def load_challenger_bundle(self, artifact_name: str, reference: str) -> LoadedModelBundle:
        """
        Resolve, checksum-verify, schema-validate, and warm up a challenger artifact
        strictly in isolation without mutating the active model or rollback history.
        """
        try:
            resolved = self.primary_provider.resolve(artifact_name, reference)
            if not self.primary_provider.verify(resolved.path, resolved):
                raise ArtifactResolutionError(f"Provider verification failed for {resolved.path}")
            return self._load_verified_bundle(resolved)
        except ArtifactRefRejectedError:
            raise
        except Exception as exc:
            if self.settings.wandb.fallback_enabled and self.fallback_provider is not None:
                try:
                    fb_resolved = self.fallback_provider.resolve(artifact_name, reference)
                    if not self.fallback_provider.verify(fb_resolved.path, fb_resolved):
                        raise ArtifactResolutionError(f"Fallback verification failed for {fb_resolved.path}")
                    return self._load_verified_bundle(fb_resolved, source_override="local_fallback")
                except ArtifactRefRejectedError:
                    raise
                except Exception:
                    pass
            raise exc

    def _load_verified_bundle(
        self,
        resolved: ResolvedArtifact,
        source_override: Optional[str] = None,
    ) -> LoadedModelBundle:
        if source_override:
            resolved = replace(resolved, source_kind=source_override)
        self.verifier.verify(resolved.path)
        self.validator.validate(resolved.path)
        candidate = self.loader.load(resolved)
        self.warmup.warmup_and_verify(candidate)
        return candidate

    def _activate_from_provider(
        self,
        provider: ModelArtifactProvider,
        artifact_name: str,
        reference: str,
        source_override: Optional[str] = None,
        actor: str = "system",
    ) -> LoadedModelBundle:
        resolved = provider.resolve(artifact_name, reference)
        if not provider.verify(resolved.path, resolved):
            raise ArtifactResolutionError(f"Provider verification failed for {resolved.path}")
        return self._activate_resolved(resolved, source_override=source_override, actor=actor)

    def _push_history_locked(self, bundle: LoadedModelBundle) -> None:
        entry: Union[LoadedModelBundle, ResolvedArtifact] = (
            bundle if self.settings.budget.keep_live_rollback_in_memory else bundle.resolved
        )
        self._history.append(entry)
        if len(self._history) > self._max_history:
            self._history.pop(0)

    def _activate_resolved(
        self,
        resolved: ResolvedArtifact,
        source_override: Optional[str] = None,
        actor: str = "system",
    ) -> LoadedModelBundle:
        candidate = self._load_verified_bundle(resolved, source_override=source_override)
        resolved = candidate.resolved

        is_ensemble = isinstance(candidate.model, InferaEnsembleWrapper) or (
            candidate.model_config.get("architecture") == "InferaEnsembleWrapper"
        )
        detail = f"Activated {candidate.model_ref} ({resolved.source_kind})"
        if is_ensemble and self.settings.budget.profile == DeployProfile.RENDER_FREE:
            detail += " | render_free sequential ensemble guard active"

        with self._lock:
            prev_bundle = self._active_bundle
            if prev_bundle is not None:
                self._push_history_locked(prev_bundle)
            self._active_bundle = candidate
            self._model_source = resolved.source_kind
            self._last_error = None
            self._record_audit(
                action=AuditAction.ACTIVATE.value,
                actor=actor,
                artifact_name=resolved.artifact_name,
                reference=resolved.reference,
                version=resolved.version,
                status=AuditStatus.ACTIVATED.value,
                source_kind=resolved.source_kind,
                detail=detail,
            )
            if not self.settings.budget.keep_live_rollback_in_memory and prev_bundle is not None:
                del prev_bundle
                gc.collect()
            return candidate

    def _record_audit(
        self,
        action: str,
        actor: str,
        artifact_name: str,
        reference: str,
        version: Optional[str],
        status: str,
        detail: str,
        source_kind: str = "unknown",
    ) -> None:
        event = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "actor": actor,
            "artifact_name": artifact_name,
            "reference": reference,
            "version": version,
            "status": status,
            "source_kind": source_kind,
            "detail": detail,
        }
        self._audit_log.append(event)
        if len(self._audit_log) > 500:
            self._audit_log = self._audit_log[-500:]
        if self.run_store is not None:
            try:
                self.run_store.record_model_audit(event)
            except Exception as exc:  # pragma: no cover - defensive DB isolation
                logger.warning("Failed persisting model audit event to RunStore: %s", exc)
