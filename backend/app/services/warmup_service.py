"""Candidate model warmup and fail-safe ABSTAIN smoke verification before activation."""

from __future__ import annotations

import numpy as np
import torch

from app.services.model_loader import LoadedModelBundle
from infera_core.constants import CLASS_NAMES, COUNT_BUCKETS, SENSOR_ORDER
from infera_core.models import apply_temperature


class WarmupError(RuntimeError):
    """Raised when a candidate model fails forward-pass, calibration, or ABSTAIN smoke checks."""


class ModelWarmupService:
    """Execute synthetic active & all-zero ABSTAIN smoke passes on a LoadedModelBundle."""

    @torch.inference_mode()
    def warmup_and_verify(self, bundle: LoadedModelBundle) -> None:
        cfg = bundle.model_config
        img_sz = int(cfg.get("image_size", 64))
        n_lidar = int(cfg.get("lidar_points", 64))
        n_radar = int(cfg.get("radar_points", 32))
        dev = bundle.device
        n_sens = len(SENSOR_ORDER)

        try:
            active_batch = {
                "rgb": torch.zeros((1, 3, img_sz, img_sz), dtype=torch.float32, device=dev),
                "thermal": torch.zeros((1, 1, img_sz, img_sz), dtype=torch.float32, device=dev),
                "lidar_pts": torch.zeros((1, n_lidar, 4), dtype=torch.float32, device=dev),
                "lidar_mask": torch.ones((1, n_lidar), dtype=torch.float32, device=dev),
                "radar_pts": torch.zeros((1, n_radar, 4), dtype=torch.float32, device=dev),
                "radar_mask": torch.ones((1, n_radar), dtype=torch.float32, device=dev),
                "imu_seq": torch.zeros((1, 16, 6), dtype=torch.float32, device=dev),
                "gps_vec": torch.zeros((1, 4), dtype=torch.float32, device=dev),
                "avail_mask": torch.ones((1, n_sens), dtype=torch.float32, device=dev),
                "sync_elig": torch.ones((1, n_sens), dtype=torch.float32, device=dev),
                "quality": torch.ones((1, n_sens), dtype=torch.float32, device=dev),
                "delta_t": torch.zeros((1, n_sens), dtype=torch.float32, device=dev),
                "health_feats": torch.ones((1, n_sens, 4), dtype=torch.float32, device=dev),
            }
            out = bundle.model(active_batch)
            logits = out["logits"]
            expected_shape = (1, len(CLASS_NAMES), len(COUNT_BUCKETS))
            if tuple(logits.shape) != expected_shape:
                raise WarmupError(f"Expected logits shape {expected_shape}, got {tuple(logits.shape)}.")
            if not torch.isfinite(logits).all():
                raise WarmupError("Non-finite logits emitted during active warmup forward pass.")
            if not bool(out["has_evidence"].any()):
                raise WarmupError("Active warmup forward pass failed to detect sensor evidence.")

            cal_probs = apply_temperature(logits.cpu().numpy(), float(bundle.calibration["temperature"]))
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
        except WarmupError:
            raise
        except Exception as exc:
            raise WarmupError(f"Candidate warmup inference crashed: {exc}") from exc
