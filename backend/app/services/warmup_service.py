"""Candidate model warmup and fail-safe ABSTAIN smoke verification before activation."""

from __future__ import annotations

from typing import Optional
import numpy as np
import torch

from app.services.model_loader import LoadedModelBundle
from infera_core.modalities.handlers import ModalityHandlerRegistry, get_default_modality_registry
from infera_core.models import apply_temperature


class WarmupError(RuntimeError):
    """Raised when a candidate model fails forward-pass, calibration, or ABSTAIN smoke checks."""


class ModelWarmupService:
    """Execute synthetic active & all-zero ABSTAIN smoke passes on any DomainPack bundle."""

    def __init__(self, modality_registry: Optional[ModalityHandlerRegistry] = None):
        self.modality_registry = modality_registry or get_default_modality_registry()

    @torch.inference_mode()
    def warmup_and_verify(self, bundle: LoadedModelBundle) -> None:
        cfg = bundle.model_config
        pack = bundle.domain_pack
        dev = bundle.device
        n_sens = len(pack.sensor_order)
        n_cls = len(pack.class_names)
        n_bkt = len(pack.output_buckets)

        try:
            active_batch = {}
            for spec in pack.modality_specs:
                handler = self.modality_registry.get(spec.handler_type)
                active_batch.update(handler.dummy_batch_tensors(cfg, dev, spec))

            active_batch.update(
                {
                    "avail_mask": torch.ones((1, n_sens), dtype=torch.float32, device=dev),
                    "sync_elig": torch.ones((1, n_sens), dtype=torch.float32, device=dev),
                    "quality": torch.ones((1, n_sens), dtype=torch.float32, device=dev),
                    "delta_t": torch.zeros((1, n_sens), dtype=torch.float32, device=dev),
                    "health_feats": torch.ones((1, n_sens, 4), dtype=torch.float32, device=dev),
                }
            )
            out = bundle.model(active_batch)
            logits = out["logits"]
            expected_shape = (1, n_cls, n_bkt)
            if tuple(logits.shape) != expected_shape:
                raise WarmupError(f"Expected logits shape {expected_shape}, got {tuple(logits.shape)}.")
            if not torch.isfinite(logits).all():
                raise WarmupError("Non-finite logits emitted during active warmup forward pass.")
            if not bool(out["has_evidence"].any()):
                raise WarmupError("Active warmup forward pass failed to detect sensor evidence.")

            class_bias = bundle.calibration.get("class_logit_bias")
            cal_probs = apply_temperature(
                logits.cpu().numpy(),
                float(bundle.calibration["temperature"]),
                class_logit_bias=class_bias,
                has_evidence=out["has_evidence"].cpu().numpy(),
            )
            if not np.allclose(cal_probs.sum(axis=-1), 1.0, atol=1e-4):
                raise WarmupError("Temperature-calibrated probabilities do not sum to 1.")

            zero_batch = dict(active_batch)
            zero_batch["avail_mask"] = torch.zeros((1, n_sens), dtype=torch.float32, device=dev)
            zero_batch["sync_elig"] = torch.zeros((1, n_sens), dtype=torch.float32, device=dev)
            zero_batch["quality"] = torch.zeros((1, n_sens), dtype=torch.float32, device=dev)
            z_out = bundle.model(zero_batch)
            if bool(z_out["has_evidence"].any()):
                raise WarmupError("All-zero availability pass must yield has_evidence=False.")
            if not torch.allclose(z_out["logits"], torch.zeros_like(z_out["logits"]), atol=1e-5):
                raise WarmupError("All-zero availability pass must clamp logits to zero.")

            z_cal = apply_temperature(
                z_out["logits"].cpu().numpy(),
                float(bundle.calibration["temperature"]),
                class_logit_bias=class_bias,
                has_evidence=z_out["has_evidence"].cpu().numpy(),
            )
            if not np.allclose(z_cal, 1.0 / float(n_bkt), atol=1e-4):
                raise WarmupError("All-zero ABSTAIN probabilities must remain uniform even with class_logit_bias.")
        except WarmupError:
            raise
        except Exception as exc:
            raise WarmupError(f"Candidate warmup inference crashed: {exc}") from exc
