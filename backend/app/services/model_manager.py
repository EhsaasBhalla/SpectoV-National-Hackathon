"""Thread-safe model registry manager supporting validation, atomic hot-swap, fallback, and rollback."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import threading
from typing import Any, Dict, List, Optional

from app.config import AppSettings
from app.providers.base import ArtifactResolutionError, ModelArtifactProvider, ResolvedArtifact
from app.services.artifact_verifier import ArtifactVerifier
from app.services.contract_validator import ModelContractValidator
from app.services.model_loader import LoadedModelBundle, ModelLoader
from app.services.warmup_service import ModelWarmupService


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
    ):
        self.settings = settings
        self.primary_provider = primary_provider
        self.fallback_provider = fallback_provider
        self.verifier = verifier or ArtifactVerifier()
        self.validator = validator or ModelContractValidator()
        self.loader = loader or ModelLoader()
        self.warmup = warmup or ModelWarmupService()

        self._lock = threading.RLock()
        self._active_bundle: Optional[LoadedModelBundle] = None
        self._history: List[LoadedModelBundle] = []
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
                action="startup_degraded",
                actor="system",
                artifact_name=self.settings.wandb.artifact_name,
                reference=self.settings.wandb.model_ref,
                version=None,
                status="degraded_unloaded",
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
                    action="activate_rejected",
                    actor=actor,
                    artifact_name=artifact_name,
                    reference=reference,
                    version=None,
                    status="rejected",
                    detail=str(exc),
                )
            raise

    def refresh(self, actor: str = "admin") -> LoadedModelBundle:
        """Refresh the currently configured default artifact reference cleanly."""
        return self.activate(self.settings.wandb.artifact_name, self.settings.wandb.model_ref, actor=actor)

    def rollback(self, actor: str = "admin") -> LoadedModelBundle:
        """Atomically restore the immediately preceding validated LoadedModelBundle."""
        with self._lock:
            if not self._history:
                raise RollbackUnavailableError("No previous known-good model bundle is available for rollback.")
            target = self._history.pop()
            prev = self._active_bundle
            self._active_bundle = target
            self._model_source = target.resolved.source_kind
            self._last_error = None
            self._record_audit(
                action="rollback",
                actor=actor,
                artifact_name=target.resolved.artifact_name,
                reference=target.resolved.reference,
                version=target.resolved.version,
                status="activated",
                detail=f"Rolled back from {prev.model_ref if prev else 'none'} to {target.model_ref}",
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
            "last_error": last_err,
        }

    def get_active_metadata(self) -> Optional[Dict[str, Any]]:
        bundle = self.get_active_bundle()
        if bundle is None:
            return None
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
            "contract_version": bundle.model_contract.get("contract_version"),
            "preprocess_version": bundle.model_contract.get("preprocess_version"),
            "calibration_version": bundle.model_contract.get("calibration_version"),
            "evaluation_summary": bundle.metrics_summary,
        }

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

    def _activate_resolved(
        self,
        resolved: ResolvedArtifact,
        source_override: Optional[str] = None,
        actor: str = "system",
    ) -> LoadedModelBundle:
        if source_override:
            resolved = replace(resolved, source_kind=source_override)
        self.verifier.verify(resolved.path)
        self.validator.validate(resolved.path)
        candidate = self.loader.load(resolved)
        self.warmup.warmup_and_verify(candidate)

        with self._lock:
            if self._active_bundle is not None:
                self._history.append(self._active_bundle)
            self._active_bundle = candidate
            self._model_source = resolved.source_kind
            self._last_error = None
            self._record_audit(
                action="activate",
                actor=actor,
                artifact_name=resolved.artifact_name,
                reference=resolved.reference,
                version=resolved.version,
                status="activated",
                detail=f"Activated {candidate.model_ref} ({resolved.source_kind})",
            )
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
    ) -> None:
        self._audit_log.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "action": action,
            "actor": actor,
            "artifact_name": artifact_name,
            "reference": reference,
            "version": version,
            "status": status,
            "detail": detail,
        })
