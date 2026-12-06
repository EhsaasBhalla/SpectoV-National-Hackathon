"""INFERA PyTorch multimodal encoders (V1/V2/V3 parity + schema-driven domain extensibility), fusion, ensemble wrapper, and calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from infera_core.constants import CLASS_NAMES, COUNT_BUCKETS, SENSOR_ORDER
from infera_core.domains.registry import get_default_domain_registry

try:
    import torchvision
    HAS_TORCHVISION = True
except Exception:
    torchvision = None  # type: ignore[assignment]
    HAS_TORCHVISION = False

_TORCHVISION_BACKBONES = ("mobilenet_v3_small", "resnet18", "densenet121", "efficientnet_b0", "convnext_tiny")
_THERMAL_AVGCONV_BASES = ("resnet18", "densenet121", "efficientnet_b0", "mobilenet_v3_small")


def _freeze_bn_eval(module: nn.Module) -> None:
    """Keep frozen BatchNorm running statistics steady across eval/fine-tuning."""
    for sub in module.modules():
        if isinstance(sub, (nn.BatchNorm2d, nn.BatchNorm1d)):
            sub.eval()


def _adapt_first_conv_to_1ch(model: nn.Module) -> None:
    """Convert first 3-channel Conv2d stem to 1-channel preserving stride/padding/bias."""
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Conv2d) and mod.in_channels == 3:
            new_conv = nn.Conv2d(
                1,
                mod.out_channels,
                kernel_size=mod.kernel_size,
                stride=mod.stride,
                padding=mod.padding,
                dilation=mod.dilation,
                groups=1,
                bias=(mod.bias is not None),
            )
            with torch.no_grad():
                new_conv.weight.copy_(mod.weight.mean(dim=1, keepdim=True))
                if mod.bias is not None and new_conv.bias is not None:
                    new_conv.bias.copy_(mod.bias)
            parts = name.split(".")
            parent = model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], new_conv)
            return


def _check_missing_torchvision_error(exc: Exception, backbones: Sequence[str]) -> None:
    if HAS_TORCHVISION:
        return
    for raw in backbones:
        b = str(raw or "").lower()
        base = b[:-8] if b.endswith("_avgconv") else b
        if b in _TORCHVISION_BACKBONES or (b.endswith("_avgconv") and base in _THERMAL_AVGCONV_BASES):
            raise RuntimeError(f"Checkpoint backbone '{raw}' requires 'torchvision' installed: {exc}") from exc


class CompactCNNEncoder(nn.Module):
    def __init__(self, in_ch: int, emb_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
            nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.BatchNorm2d(96), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.1),
            nn.Linear(96, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MiniResNetEncoder(nn.Module):
    """Lightweight residual fallback matching notebook state_dict keys when torchvision is absent."""

    def __init__(self, in_ch: int, emb_dim: int):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.b1_a = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32))
        self.down = nn.Sequential(nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.b2_a = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.1), nn.Linear(64, emb_dim), nn.LayerNorm(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = F.relu(h + self.b1_a(h), inplace=True)
        h = self.down(h)
        h = F.relu(h + self.b2_a(h), inplace=True)
        return self.head(h)


class MiniDenseEncoder(nn.Module):
    """Lightweight dense-concatenation fallback matching notebook state_dict keys."""

    def __init__(self, in_ch: int, emb_dim: int):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, 24, 3, stride=2, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True))
        self.l1 = nn.Sequential(nn.Conv2d(24, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True))
        self.l2 = nn.Sequential(nn.Conv2d(48, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.1), nn.Linear(80, emb_dim), nn.LayerNorm(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.stem(x)
        h1 = self.l1(h0)
        cat1 = torch.cat([h0, h1], dim=1)
        h2 = self.l2(cat1)
        return self.head(torch.cat([cat1, h2], dim=1))


class RGBEncoder(nn.Module):
    """Supports MobileNetV3-Small, ResNet18, DenseNet121, EfficientNet-B0, ConvNeXt-Tiny, or compact fallbacks."""

    def __init__(self, emb_dim: int, use_pretrained: bool = False, backbone_type: str = "auto", in_ch: int = 3):
        super().__init__()
        self.using_pretrained_arch = False
        self.backbone_name = "compact_cnn"
        self._frozen_prefix: List[nn.Module] = []
        target = "mobilenet_v3_small" if backbone_type == "auto" else backbone_type

        if HAS_TORCHVISION and in_ch == 3 and target in _TORCHVISION_BACKBONES:
            try:
                if target == "mobilenet_v3_small":
                    w = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT if use_pretrained else None
                    m = torchvision.models.mobilenet_v3_small(weights=w)
                    in_f = m.classifier[0].in_features
                    m.classifier = nn.Identity()
                    self._frozen_prefix = list(m.features[:-2])
                elif target == "resnet18":
                    w = torchvision.models.ResNet18_Weights.DEFAULT if use_pretrained else None
                    m = torchvision.models.resnet18(weights=w)
                    in_f = m.fc.in_features
                    m.fc = nn.Identity()
                    self._frozen_prefix = [m.conv1, m.bn1, m.layer1, m.layer2, m.layer3]
                elif target == "densenet121":
                    w = torchvision.models.DenseNet121_Weights.DEFAULT if use_pretrained else None
                    m = torchvision.models.densenet121(weights=w)
                    in_f = m.classifier.in_features
                    m.classifier = nn.Identity()
                    self._frozen_prefix = list(m.features.children())[:-2]
                elif target == "convnext_tiny":
                    w = torchvision.models.ConvNeXt_Tiny_Weights.DEFAULT if use_pretrained else None
                    m = torchvision.models.convnext_tiny(weights=w)
                    in_f = m.classifier[2].in_features
                    m.classifier[2] = nn.Identity()
                    self._frozen_prefix = list(m.features[:-2])
                else:
                    w = torchvision.models.EfficientNet_B0_Weights.DEFAULT if use_pretrained else None
                    m = torchvision.models.efficientnet_b0(weights=w)
                    in_f = m.classifier[1].in_features
                    m.classifier = nn.Identity()
                    self._frozen_prefix = list(m.features[:-2])

                self.set_backbone_frozen(True)
                self.backbone = m
                self.proj = nn.Sequential(nn.Dropout(0.15), nn.Linear(in_f, emb_dim), nn.LayerNorm(emb_dim))
                self.using_pretrained_arch = True
                self.backbone_name = target
                return
            except Exception:
                pass

        if target in ("resnet18", "convnext_tiny", "mini_resnet"):
            self.backbone = MiniResNetEncoder(in_ch, emb_dim)
            self.backbone_name = "mini_resnet"
        elif target in ("densenet121", "mini_densenet"):
            self.backbone = MiniDenseEncoder(in_ch, emb_dim)
            self.backbone_name = "mini_densenet"
        else:
            self.backbone = CompactCNNEncoder(in_ch, emb_dim)
            self.backbone_name = "compact_cnn"
        self.proj = nn.Identity()

    def set_backbone_frozen(self, frozen: bool) -> None:
        for mod in self._frozen_prefix:
            for p in mod.parameters():
                p.requires_grad = not frozen

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.using_pretrained_arch:
            _freeze_bn_eval(self.backbone)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))


class ThermalEncoder(nn.Module):
    """1-channel Thermal IR encoder matching V1/V2/V3 checkpoint keys."""

    def __init__(self, emb_dim: int, use_pretrained: bool = False, backbone_type: str = "compact_cnn"):
        super().__init__()
        self.using_pretrained_arch = False
        self.backbone_name = "compact_cnn"
        self._frozen_prefix: List[nn.Module] = []
        base_arch = backbone_type[:-8] if str(backbone_type).endswith("_avgconv") else ""

        if HAS_TORCHVISION and str(backbone_type).endswith("_avgconv") and base_arch in _THERMAL_AVGCONV_BASES:
            try:
                if base_arch == "resnet18":
                    w = torchvision.models.ResNet18_Weights.DEFAULT if use_pretrained else None
                    m = torchvision.models.resnet18(weights=w)
                    in_f = m.fc.in_features
                    m.fc = nn.Identity()
                    self._frozen_prefix = [m.bn1, m.layer1, m.layer2, m.layer3]
                elif base_arch == "densenet121":
                    w = torchvision.models.DenseNet121_Weights.DEFAULT if use_pretrained else None
                    m = torchvision.models.densenet121(weights=w)
                    in_f = m.classifier.in_features
                    m.classifier = nn.Identity()
                    self._frozen_prefix = list(m.features.children())[:-2]
                elif base_arch == "efficientnet_b0":
                    w = torchvision.models.EfficientNet_B0_Weights.DEFAULT if use_pretrained else None
                    m = torchvision.models.efficientnet_b0(weights=w)
                    in_f = m.classifier[1].in_features
                    m.classifier = nn.Identity()
                    self._frozen_prefix = list(m.features[:-2])
                else:
                    w = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT if use_pretrained else None
                    m = torchvision.models.mobilenet_v3_small(weights=w)
                    in_f = m.classifier[0].in_features
                    m.classifier = nn.Identity()
                    self._frozen_prefix = list(m.features[:-2])

                _adapt_first_conv_to_1ch(m)
                self.set_backbone_frozen(True)
                self.backbone = m
                self.proj = nn.Sequential(nn.Dropout(0.15), nn.Linear(in_f, emb_dim), nn.LayerNorm(emb_dim))
                self.using_pretrained_arch = True
                self.backbone_name = backbone_type
                return
            except Exception:
                pass

        if str(backbone_type).endswith("_avgconv") or "resnet" in str(backbone_type) or "dense" in str(backbone_type):
            self.backbone = MiniResNetEncoder(1, emb_dim)
            self.backbone_name = "mini_resnet_1ch"
        else:
            self.backbone = CompactCNNEncoder(1, emb_dim)
            self.backbone_name = "compact_cnn"
        self.proj = nn.Identity()

    def set_backbone_frozen(self, frozen: bool) -> None:
        for mod in self._frozen_prefix:
            for p in mod.parameters():
                p.requires_grad = not frozen

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.using_pretrained_arch:
            _freeze_bn_eval(self.backbone)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))


class PointSetEncoder(nn.Module):
    """Supports both V1/V2 PointNet MLP and V3 Dual-BEV (PointNet + 24x24 6-channel BEV CNN)."""

    def __init__(
        self,
        in_dim: int,
        emb_dim: int,
        use_bev: bool = False,
        grid_size: int = 24,
        v3_style: Optional[bool] = None,
    ):
        super().__init__()
        self.use_bev = bool(use_bev)
        self.grid_size = int(grid_size)
        self.v3_style = self.use_bev if v3_style is None else bool(v3_style)
        act_fn = nn.GELU if self.v3_style else lambda: nn.ReLU(inplace=True)

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            act_fn(),
            nn.Linear(64, 128),
            nn.LayerNorm(128),
            act_fn(),
        )
        proj_in = 256
        if self.use_bev:
            self.bev_conv = nn.Sequential(
                nn.Conv2d(6, 24, kernel_size=3, padding=1),
                nn.GroupNorm(4, 24),
                nn.GELU(),
                nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 48),
                nn.GELU(),
                nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
            )
            proj_in += 128 + 256
        if self.v3_style:
            self.proj = nn.Sequential(
                nn.Dropout(0.15),
                nn.Linear(proj_in, emb_dim),
                nn.LayerNorm(emb_dim),
            )
        else:
            self.proj = nn.Sequential(
                nn.Linear(proj_in, emb_dim),
                nn.LayerNorm(emb_dim),
            )

    def _rasterize_bev(self, pts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, _ = pts.shape
        G = self.grid_size
        dev = pts.device
        p_f = pts.float()
        m_f = mask.float()
        u = ((p_f[:, :, 0] / 1.5) * 0.5 + 0.5).clamp(0.0, 0.999)
        v = ((p_f[:, :, 1] / 1.5) * 0.5 + 0.5).clamp(0.0, 0.999)
        ix = (u * G).long().clamp(0, G - 1)
        iy = (v * G).long().clamp(0, G - 1)
        cell = ix * G + iy

        flat_cnt = torch.zeros(B, G * G, device=dev, dtype=torch.float32)
        flat_z = torch.zeros(B, G * G, device=dev, dtype=torch.float32)
        flat_zmax = torch.full((B, G * G), -10.0, device=dev, dtype=torch.float32)
        flat_zmin = torch.full((B, G * G), 10.0, device=dev, dtype=torch.float32)
        flat_i = torch.zeros(B, G * G, device=dev, dtype=torch.float32)
        flat_abs_i = torch.zeros(B, G * G, device=dev, dtype=torch.float32)

        z_c = p_f[:, :, 2].clamp(-5.0, 5.0)
        z_hi = torch.where(m_f > 0.5, z_c, torch.full_like(z_c, -10.0))
        z_lo = torch.where(m_f > 0.5, z_c, torch.full_like(z_c, 10.0))
        flat_cnt.scatter_add_(1, cell, m_f)
        flat_z.scatter_add_(1, cell, z_c * m_f)
        flat_i.scatter_add_(1, cell, p_f[:, :, 3] * m_f)
        flat_abs_i.scatter_add_(1, cell, p_f[:, :, 3].abs() * m_f)
        flat_zmax.scatter_reduce_(1, cell, z_hi, reduce="amax", include_self=True)
        flat_zmin.scatter_reduce_(1, cell, z_lo, reduce="amin", include_self=True)

        has_cell = (flat_cnt > 0.5).float()
        denom = flat_cnt.clamp_min(1.0)
        z_mean = flat_z / denom
        z_max = flat_zmax * has_cell
        z_span = (flat_zmax - flat_zmin).clamp(0.0, 6.0) * has_cell
        grid = torch.stack(
            [torch.log1p(flat_cnt), z_mean, z_max, z_span, flat_i / denom, flat_abs_i / denom],
            dim=1,
        )
        return grid.view(B, 6, G, G).to(pts.dtype)

    def forward(self, pts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        feat = self.mlp(pts)
        m = mask.unsqueeze(-1)
        m_sum = m.sum(dim=1)
        denom = m_sum.clamp_min(1.0)
        mean_pool = (feat * m).sum(dim=1) / denom
        masked_feat = feat.masked_fill(m < 0.5, -1e4)
        max_pool = masked_feat.max(dim=1).values
        max_pool = torch.where(m_sum > 0, max_pool, torch.zeros_like(max_pool))
        pt_vec = torch.cat([mean_pool, max_pool], dim=-1)

        if self.use_bev:
            has_pts = (m_sum > 0.5).to(pts.dtype)
            bev = self._rasterize_bev(pts, mask)
            bf = self.bev_conv(bev)
            b_avg = F.adaptive_avg_pool2d(bf, 1).flatten(1)
            b_max = F.adaptive_max_pool2d(bf, 1).flatten(1)
            b_q2 = F.adaptive_max_pool2d(bf, 2).flatten(1)
            bev_vec = torch.cat([b_avg, b_max, b_q2], dim=-1) * has_pts
            out = self.proj(torch.cat([pt_vec, bev_vec], dim=-1))
            return out * has_pts

        out = self.proj(pt_vec)
        if self.v3_style:
            has_pts = (m_sum > 0.5).to(pts.dtype)
            return out * has_pts
        return out


class IMUEncoder(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, emb_dim),
            nn.LayerNorm(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.transpose(1, 2))


class GPSEncoder(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32), nn.ReLU(inplace=True),
            nn.Linear(32, emb_dim), nn.LayerNorm(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _default_cmht_sensor_configs() -> List[Dict[str, Any]]:
    return get_default_domain_registry().get("cmht").encoder_sensor_configs()


def _build_stream_encoder(
    spec: Dict[str, Any],
    emb_dim: int,
    *,
    use_pretrained_rgb: bool,
    rgb_backbone: str,
    thermal_backbone: str,
    use_bev_pointnet: bool,
    v3_pointnet: bool,
) -> nn.Module:
    sid = str(spec["sensor_id"])
    htype = str(spec.get("handler_type", "vector_telemetry")).lower()
    shape = spec.get("default_shape") or ()
    cfg = spec.get("config") or {}

    if htype == "image_2d":
        ch = int(shape[0]) if len(shape) == 3 else int(cfg.get("channels", 1))
        is_th = bool(cfg.get("is_thermal", ch == 1))
        if is_th and ch == 1:
            return ThermalEncoder(emb_dim, use_pretrained=use_pretrained_rgb, backbone_type=thermal_backbone)
        return RGBEncoder(emb_dim, use_pretrained=use_pretrained_rgb, backbone_type=rgb_backbone, in_ch=ch)
    if htype == "point_cloud_4d":
        feat_dim = int(shape[1]) if len(shape) == 2 else 4
        return PointSetEncoder(feat_dim, emb_dim, use_bev=use_bev_pointnet, v3_style=v3_pointnet)
    if htype == "timeseries_1d":
        in_ch = int(shape[1]) if len(shape) == 2 else 6
        return IMUEncoder(in_ch, emb_dim)
    in_dim = int(shape[0]) if len(shape) >= 1 else 4
    return GPSEncoder(in_dim, emb_dim)


class InferaMultiModalNet(nn.Module):
    """Schema-driven reliability-gated multimodal network matching V1, V2, V3, and extensible domain bundles."""

    def __init__(
        self,
        num_classes: int = len(CLASS_NAMES),
        num_buckets: int = len(COUNT_BUCKETS),
        emb_dim: int = 128,
        fusion_mode: str = "gated",
        use_pretrained_rgb: bool = False,
        rgb_backbone: str = "auto",
        thermal_backbone: str = "compact_cnn",
        enable_latent_reconstruction: bool = False,
        sensor_specs: Optional[Sequence[Dict[str, Any]]] = None,
        use_v3_modal_tokens: bool = False,
        use_v3_transformer: bool = False,
        use_v3_fusion_head: bool = False,
        enable_imputation: bool = False,
        use_bev_pointnet: bool = False,
        v3_pointnet: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_buckets = num_buckets
        self.emb_dim = emb_dim
        self.fusion_mode = fusion_mode
        self.enable_latent_reconstruction = bool(enable_latent_reconstruction)
        self.use_v3_transformer = bool(use_v3_transformer or fusion_mode == "transformer")
        self.use_v3_modal_tokens = bool(use_v3_modal_tokens or self.use_v3_transformer)
        self.use_v3_fusion_head = bool(use_v3_fusion_head or self.use_v3_transformer)
        self.enable_imputation = bool(enable_imputation and self.enable_latent_reconstruction)

        resolved_specs = [dict(s) for s in (sensor_specs or _default_cmht_sensor_configs())]
        self._sensor_meta: List[Dict[str, Any]] = resolved_specs
        self.sensor_order: List[str] = [str(s["sensor_id"]) for s in resolved_specs]
        n_sensors = len(self.sensor_order)

        self.encoders = nn.ModuleDict({
            str(s["sensor_id"]): _build_stream_encoder(
                s,
                emb_dim,
                use_pretrained_rgb=use_pretrained_rgb,
                rgb_backbone=rgb_backbone,
                thermal_backbone=thermal_backbone,
                use_bev_pointnet=use_bev_pointnet,
                v3_pointnet=v3_pointnet,
            )
            for s in resolved_specs
        })
        rgb_enc = self.encoders["rgb"] if "rgb" in self.encoders else None
        th_enc = self.encoders["thermal"] if "thermal" in self.encoders else None
        self.rgb_backbone = getattr(rgb_enc, "backbone_name", rgb_backbone)
        self.thermal_backbone = getattr(th_enc, "backbone_name", thermal_backbone)

        self.branch_heads = nn.ModuleDict({
            s: nn.Linear(emb_dim, num_classes * num_buckets) for s in self.sensor_order
        })
        self.gate_nets = nn.ModuleDict({
            s: nn.Sequential(nn.Linear(emb_dim + 4 + 1, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))
            for s in self.sensor_order
        })
        self.proj_nets = nn.ModuleDict({
            s: nn.Linear(emb_dim, emb_dim) for s in self.sensor_order
        })

        if self.use_v3_modal_tokens:
            self.modal_tokens = nn.Parameter(torch.randn(1, n_sensors, emb_dim) * 0.02)
            self.qual_proj = nn.Linear(1, emb_dim)

        if fusion_mode == "concat_mlp":
            self.concat_fuse = nn.Sequential(
                nn.Linear(emb_dim * n_sensors, emb_dim * 2),
                nn.ReLU(inplace=True),
                nn.Dropout(0.15),
                nn.Linear(emb_dim * 2, emb_dim),
                nn.LayerNorm(emb_dim),
            )
        elif fusion_mode in ("attention", "transformer"):
            if self.use_v3_transformer:
                self.attn_norm1 = nn.LayerNorm(emb_dim)
                self.attn = nn.MultiheadAttention(embed_dim=emb_dim, num_heads=4, batch_first=True, dropout=0.1)
                self.attn_norm2 = nn.LayerNorm(emb_dim)
                self.attn_ffn = nn.Sequential(
                    nn.Linear(emb_dim, emb_dim * 2),
                    nn.GELU(),
                    nn.Dropout(0.15),
                    nn.Linear(emb_dim * 2, emb_dim),
                )
                self.attn_norm = nn.LayerNorm(emb_dim)
            else:
                self.attn = nn.MultiheadAttention(embed_dim=emb_dim, num_heads=4, batch_first=True, dropout=0.1)
                self.attn_norm = nn.LayerNorm(emb_dim)

        if self.use_v3_fusion_head:
            self.fusion_head = nn.Sequential(
                nn.Linear(emb_dim, emb_dim),
                nn.LayerNorm(emb_dim),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(emb_dim, num_classes * num_buckets),
            )
        else:
            self.fusion_head = nn.Sequential(
                nn.Linear(emb_dim, emb_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(0.20),
                nn.Linear(emb_dim, num_classes * num_buckets),
            )

        if self.enable_latent_reconstruction:
            self.latent_recon_heads = nn.ModuleDict({
                s: nn.Sequential(
                    nn.Linear(emb_dim, emb_dim),
                    nn.GELU(),
                    nn.LayerNorm(emb_dim),
                    nn.Linear(emb_dim, emb_dim),
                )
                for s in self.sensor_order
            })
            self.desc_recon_heads = nn.ModuleDict({
                s: nn.Sequential(
                    nn.Linear(emb_dim, 64),
                    nn.GELU(),
                    nn.Linear(64, 9),
                    nn.Sigmoid(),
                )
                for s in self.sensor_order
            })
            if self.enable_imputation:
                self.imp_fusion = nn.Sequential(
                    nn.Linear(emb_dim * n_sensors, emb_dim),
                    nn.LayerNorm(emb_dim),
                    nn.GELU(),
                )
                self.imp_gate = nn.Parameter(torch.tensor(0.25))

    def _encode_stream(self, spec: Dict[str, Any], batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        sid = str(spec["sensor_id"])
        enc = self.encoders[sid]
        tkey = str(spec.get("tensor_key", sid))
        mkey = spec.get("mask_key")
        if str(spec.get("handler_type", "")).lower() == "point_cloud_4d" and mkey:
            return enc(batch[tkey], batch[str(mkey)])
        return enc(batch[tkey])

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        avail = batch["avail_mask"]
        B = avail.shape[0]
        raw_embs = {str(s["sensor_id"]): self._encode_stream(s, batch) for s in self._sensor_meta}

        sync_elig = batch["sync_elig"]
        quality = batch["quality"]
        delta_t = batch["delta_t"]
        hfeats = batch["health_feats"]

        branch_logits = {}
        raw_gates = []
        proj_embs = []
        raw_proj_embs = []
        for idx, s in enumerate(self.sensor_order):
            z = raw_embs[s]
            branch_logits[s] = self.branch_heads[s](z).view(B, self.num_classes, self.num_buckets)
            g_in = torch.cat([z, hfeats[:, idx, :], delta_t[:, idx : idx + 1]], dim=-1)
            g_learned = torch.sigmoid(self.gate_nets[s](g_in)).squeeze(-1)
            g_m = avail[:, idx] * sync_elig[:, idx] * quality[:, idx] * g_learned
            raw_gates.append(g_m)
            raw_p = self.proj_nets[s](z)
            raw_proj_embs.append(raw_p)
            proj_embs.append(raw_p * avail[:, idx : idx + 1])

        gates = torch.stack(raw_gates, dim=1)
        denom = gates.sum(dim=1, keepdim=True)
        has_evidence = (avail * (sync_elig > 0).float()).sum(dim=1) > 0
        alphas = torch.where(denom > 1e-6, gates / denom.clamp_min(1e-6), torch.zeros_like(gates))

        stacked_proj = torch.stack(proj_embs, dim=1)
        if self.fusion_mode == "concat_mlp":
            z_fused = self.concat_fuse(stacked_proj.reshape(B, -1))
        elif fusion_mode_att := (self.fusion_mode in ("attention", "transformer")):
            del fusion_mode_att
            pad_mask = (avail * (sync_elig > 0).float()) < 0.5
            safe_pad = pad_mask.clone()
            safe_pad[~has_evidence, 0] = False
            if self.use_v3_transformer:
                act_m = (avail * (sync_elig > 0).float()).to(stacked_proj.dtype).unsqueeze(-1)
                rel_scale = ((0.20 + 0.80 * quality.clamp(0.0, 1.0)) * avail * (sync_elig > 0).float()).to(stacked_proj.dtype)
                tok = (
                    stacked_proj
                    + self.modal_tokens.to(stacked_proj.dtype) * act_m
                    + self.qual_proj(quality.to(stacked_proj.dtype).unsqueeze(-1)) * act_m
                )
                qkv = self.attn_norm1(tok)
                v_scaled = qkv * rel_scale.to(qkv.dtype).unsqueeze(-1)
                attn_out, _ = self.attn(qkv, qkv, v_scaled, key_padding_mask=safe_pad)
                tok = tok + attn_out
                tok = tok + self.attn_ffn(self.attn_norm2(tok))
                z_gate = (stacked_proj * alphas.to(stacked_proj.dtype).unsqueeze(-1)).sum(dim=1)
                z_fused = z_gate + (self.attn_norm(tok) * alphas.to(tok.dtype).unsqueeze(-1)).sum(dim=1)
            else:
                attn_out, _ = self.attn(stacked_proj, stacked_proj, stacked_proj, key_padding_mask=safe_pad)
                z_fused = (self.attn_norm(attn_out) * alphas.unsqueeze(-1)).sum(dim=1)
        else:
            z_fused = (stacked_proj * alphas.unsqueeze(-1)).sum(dim=1)

        recon_latents: Optional[Dict[str, torch.Tensor]] = None
        recon_descs: Optional[Dict[str, torch.Tensor]] = None
        if self.enable_latent_reconstruction:
            ev_f = has_evidence.float().unsqueeze(-1)
            recon_latents = {
                s: self.latent_recon_heads[s](z_fused) * ev_f.to(z_fused.dtype)
                for s in self.sensor_order
            }
            recon_descs = {
                s: self.desc_recon_heads[s](z_fused) * ev_f.to(z_fused.dtype)
                for s in self.sensor_order
            }
            if self.enable_imputation:
                recon_stack = torch.stack([recon_latents[s] for s in self.sensor_order], dim=1)
                act_flat = avail * (sync_elig > 0).float()
                miss_mask = ((1.0 - act_flat) * ev_f).to(z_fused.dtype).unsqueeze(-1)
                has_miss = (miss_mask.sum(dim=(1, 2)) > 0.5).to(z_fused.dtype).unsqueeze(-1) * ev_f.to(z_fused.dtype)
                imp_tokens = (
                    stacked_proj * act_flat.to(z_fused.dtype).unsqueeze(-1)
                    + recon_stack.to(z_fused.dtype) * miss_mask
                    + (self.modal_tokens.to(z_fused.dtype) if self.use_v3_modal_tokens else 0.0)
                )
                z_imp = self.imp_fusion(imp_tokens.reshape(B, -1)).to(z_fused.dtype)
                imp_w = (torch.sigmoid(self.imp_gate) * 0.5).to(z_fused.dtype)
                z_fused = z_fused + imp_w * z_imp * has_miss

        logits = self.fusion_head(z_fused).view(B, self.num_classes, self.num_buckets)
        logits = torch.where(has_evidence[:, None, None], logits, torch.zeros_like(logits))
        out_dict: Dict[str, Any] = {
            "logits": logits,
            "branch_logits": branch_logits,
            "alphas": alphas,
            "gates": gates,
            "has_evidence": has_evidence,
            "proj_embs": {s: proj_embs[idx] for idx, s in enumerate(self.sensor_order)},
            "raw_proj_embs": {s: raw_proj_embs[idx] for idx, s in enumerate(self.sensor_order)},
            "z_fused": z_fused,
        }
        if recon_latents is not None and recon_descs is not None:
            out_dict["recon_latents"] = recon_latents
            out_dict["recon_descs"] = recon_descs
        return out_dict


class InferaEnsembleWrapper(nn.Module):
    """Weighted multimodal ensemble wrapper matching exported model_export/ packages."""

    def __init__(
        self,
        members: List[nn.Module],
        weights: Sequence[float],
        member_names: Sequence[str],
        sensor_order: Optional[Sequence[str]] = None,
    ):
        super().__init__()
        self.members = nn.ModuleList(members)
        w = torch.tensor(list(weights), dtype=torch.float32)
        w = w / w.sum().clamp_min(1e-8)
        self.register_buffer("weights", w)
        self.member_names = list(member_names)
        inferred_order = getattr(members[0], "sensor_order", SENSOR_ORDER) if members else SENSOR_ORDER
        self.sensor_order = list(sensor_order or inferred_order)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        p_mix = None
        alphas_mix = None
        gates_mix = None
        has_ev = None
        branch_pmix: Dict[str, Optional[torch.Tensor]] = {s: None for s in self.sensor_order}
        proj_mix: Dict[str, Optional[torch.Tensor]] = {s: None for s in self.sensor_order}
        recon_lat_mix: Dict[str, Optional[torch.Tensor]] = {s: None for s in self.sensor_order}
        recon_desc_mix: Dict[str, Optional[torch.Tensor]] = {s: None for s in self.sensor_order}
        recon_w_sum = 0.0
        z_fused_mix = None
        member_probs_list: List[torch.Tensor] = []

        for k, mod in enumerate(self.members):
            wk = self.weights[k]
            out = mod(batch)
            pk_raw = F.softmax(out["logits"], dim=-1)
            member_probs_list.append(pk_raw)
            pk = pk_raw * wk
            p_mix = pk if p_mix is None else (p_mix + pk)
            ak = out["alphas"] * wk
            alphas_mix = ak if alphas_mix is None else (alphas_mix + ak)
            gk = out["gates"] * wk
            gates_mix = gk if gates_mix is None else (gates_mix + gk)
            has_ev = out["has_evidence"] if has_ev is None else (has_ev | out["has_evidence"])
            has_recon = ("recon_latents" in out) and ("recon_descs" in out)
            if has_recon:
                recon_w_sum += float(wk.item())
            for s in self.sensor_order:
                bp = F.softmax(out["branch_logits"][s], dim=-1) * wk
                branch_pmix[s] = bp if branch_pmix[s] is None else (branch_pmix[s] + bp)
                pe = out.get("proj_embs", {}).get(s)
                if pe is not None:
                    weighted_pe = pe * wk
                    proj_mix[s] = weighted_pe if proj_mix[s] is None else (proj_mix[s] + weighted_pe)
                if has_recon:
                    rl = out["recon_latents"][s] * wk
                    rd = out["recon_descs"][s] * wk
                    recon_lat_mix[s] = rl if recon_lat_mix[s] is None else (recon_lat_mix[s] + rl)
                    recon_desc_mix[s] = rd if recon_desc_mix[s] is None else (recon_desc_mix[s] + rd)
            zf = out.get("z_fused")
            if zf is not None:
                weighted_zf = zf * wk
                z_fused_mix = weighted_zf if z_fused_mix is None else (z_fused_mix + weighted_zf)

        assert p_mix is not None and has_ev is not None
        ens_logits = torch.log(p_mix.clamp_min(1e-7))
        ens_logits = torch.where(has_ev[:, None, None], ens_logits, torch.zeros_like(ens_logits))
        ens_out: Dict[str, Any] = {
            "logits": ens_logits,
            "branch_logits": {
                s: torch.log(branch_pmix[s].clamp_min(1e-7))  # type: ignore[union-attr]
                for s in self.sensor_order
            },
            "member_probs": torch.stack(member_probs_list, dim=0),
            "alphas": alphas_mix,
            "gates": gates_mix,
            "has_evidence": has_ev,
            "proj_embs": {s: proj_mix[s] for s in self.sensor_order if proj_mix[s] is not None},
            "z_fused": z_fused_mix,
        }
        if recon_w_sum > 1e-6:
            inv_r = 1.0 / recon_w_sum
            ev_f = has_ev.float().unsqueeze(-1)
            ens_out["recon_latents"] = {
                s: (recon_lat_mix[s] * inv_r) * ev_f
                for s in self.sensor_order
                if recon_lat_mix[s] is not None
            }
            ens_out["recon_descs"] = {
                s: (recon_desc_mix[s] * inv_r) * ev_f
                for s in self.sensor_order
                if recon_desc_mix[s] is not None
            }
        return ens_out


def apply_temperature(
    logits_np: np.ndarray,
    temperature: float,
    class_logit_bias: Optional[Any] = None,
    has_evidence: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply temperature scaling and optional V3 per-class logit bias on evidenced samples only."""
    arr = np.asarray(logits_np, dtype=np.float64)
    if class_logit_bias is not None:
        b = np.asarray(class_logit_bias, dtype=np.float64)
        if b.shape == arr.shape[-2:]:
            if has_evidence is None:
                ev_mask = np.abs(arr).max(axis=(-2, -1)) > 1e-7
            else:
                ev_mask = np.asarray(has_evidence, dtype=bool)
            expand_shape = arr.shape[:-2] + (1, 1)
            arr = np.where(ev_mask.reshape(expand_shape), arr + b, arr)
    scaled = arr / max(float(temperature), 0.05)
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    probs = np.exp(scaled)
    return probs / probs.sum(axis=-1, keepdims=True)


def compute_scene_uncertainty(probs_np: np.ndarray) -> np.ndarray:
    """Compute mean normalized Shannon entropy across classes in [0, 1]."""
    eps = 1e-8
    p = np.clip(probs_np, eps, 1.0)
    ent = -(p * np.log(p)).sum(axis=-1) / math.log(p.shape[-1])
    return ent.mean(axis=-1)


def _js_divergence_normalized(p_a: np.ndarray, p_b: np.ndarray) -> float:
    """Mean normalized Jensen-Shannon divergence in [0, 1] across classes."""
    eps = 1e-8
    pa = np.clip(p_a, eps, 1.0)
    pb = np.clip(p_b, eps, 1.0)
    pa = pa / pa.sum(axis=-1, keepdims=True)
    pb = pb / pb.sum(axis=-1, keepdims=True)
    m = 0.5 * (pa + pb)
    kl_a = (pa * (np.log2(pa) - np.log2(m))).sum(axis=-1)
    kl_b = (pb * (np.log2(pb) - np.log2(m))).sum(axis=-1)
    return float(np.clip(0.5 * (kl_a + kl_b).mean(), 0.0, 1.0))


def compute_uncertainty_decomposition(
    cal_probs: np.ndarray,
    branch_cal_probs: Dict[str, np.ndarray],
    alphas: np.ndarray,
    sensor_health: Dict[str, Dict[str, Any]],
    has_evidence: bool,
    member_probs: Optional[np.ndarray] = None,
    sensor_order: Sequence[str] = SENSOR_ORDER,
    member_weights: Optional[np.ndarray] = None,
) -> tuple[Dict[str, Optional[float]], Dict[str, Any]]:
    """
    Compute per-sensor branch disagreement against the fused posterior plus calibrated
    ensemble epistemic/aleatoric BALD decomposition (returning null when single-model).
    """
    total_h = float(compute_scene_uncertainty(cal_probs[None])[0])
    active_sensors = [s for s in sensor_order if bool(sensor_health.get(s, {}).get("available", False))]

    branch_disagreements: Dict[str, Optional[float]] = {}
    weighted_conflict = 0.0
    max_conflict = -1.0
    conflict_sensor: Optional[str] = None

    for idx, s in enumerate(sensor_order):
        avail = bool(sensor_health.get(s, {}).get("available", False))
        if not has_evidence or not avail or s not in branch_cal_probs:
            branch_disagreements[s] = None
            continue
        if len(active_sensors) < 2:
            branch_disagreements[s] = 0.0
            continue
        jsd = round(_js_divergence_normalized(branch_cal_probs[s], cal_probs), 4)
        branch_disagreements[s] = jsd
        weighted_conflict += float(alphas[idx]) * jsd
        if jsd > max_conflict:
            max_conflict = jsd
            conflict_sensor = s

    aleatoric: Optional[float] = None
    epistemic: Optional[float] = None
    mode = "single_model"
    n_members = 1
    if member_probs is not None and member_probs.ndim == 3 and member_probs.shape[0] > 1:
        n_members = int(member_probs.shape[0])
        mode = "ensemble_bald"
        if not has_evidence:
            aleatoric = round(total_h, 4)
            epistemic = 0.0
        else:
            if member_weights is not None and len(member_weights) == n_members:
                w = np.clip(np.asarray(member_weights, dtype=np.float64), 0.0, None)
                w_sum = float(w.sum())
                w = w / w_sum if w_sum > 1e-8 else np.full(n_members, 1.0 / n_members)
            else:
                w = np.full(n_members, 1.0 / n_members, dtype=np.float64)
            member_entropies = compute_scene_uncertainty(member_probs)
            aleatoric_raw = float(np.sum(w * member_entropies))
            ens_mix = np.tensordot(w, np.asarray(member_probs, dtype=np.float64), axes=(0, 0))
            mix_h = float(compute_scene_uncertainty(ens_mix[None])[0])
            epistemic_raw = max(0.0, mix_h - aleatoric_raw)
            aleatoric = round(min(total_h, aleatoric_raw), 4)
            epistemic = round(epistemic_raw, 4)

    decomposition: Dict[str, Any] = {
        "mode": mode,
        "ensemble_members": n_members,
        "total_uncertainty": round(total_h, 4),
        "aleatoric_uncertainty": aleatoric,
        "epistemic_uncertainty": epistemic,
        "cross_modal_conflict": round(float(weighted_conflict), 4) if (has_evidence and len(active_sensors) >= 2) else 0.0,
        "highest_conflict_sensor": conflict_sensor if (has_evidence and len(active_sensors) >= 2) else None,
    }
    return branch_disagreements, decomposition


def _unwrap_state_dict(raw_obj: Any, expected_prefixes: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Extract tensor state dict cleanly from DDP ('module.') or checkpoint wrappers."""
    sd = raw_obj
    if isinstance(sd, dict) and not expected_prefixes:
        for wrapper_key in ("state_dict", "model_state_dict", "model"):
            if wrapper_key in sd and isinstance(sd[wrapper_key], dict):
                sd = sd[wrapper_key]
                break
    if not isinstance(sd, dict):
        return sd
    cleaned: Dict[str, Any] = {}
    for k, v in sd.items():
        nk = k[7:] if isinstance(k, str) and k.startswith("module.") else k
        cleaned[nk] = v
    return cleaned


def _detect_checkpoint_flags(
    sd: Dict[str, Any],
    fusion_mode: str,
    model_cfg: Dict[str, Any],
    sensor_configs: Sequence[Dict[str, Any]],
) -> Dict[str, bool]:
    """Detect V1/V2/V3 structural variants directly from checkpoint tensor keys."""
    has_sd = isinstance(sd, dict)
    pt_ids = [str(s["sensor_id"]) for s in sensor_configs if str(s.get("handler_type", "")).lower() == "point_cloud_4d"]
    use_bev = bool(model_cfg.get("use_bev_pointnet", False)) or (
        has_sd and any(f"encoders.{pid}.bev_conv.0.weight" in sd for pid in pt_ids)
    )
    v3_pt = use_bev or (
        has_sd and any(f"encoders.{pid}.proj.2.weight" in sd for pid in pt_ids)
    )
    has_recon_keys = has_sd and any(k.startswith("latent_recon_heads.") for k in sd)
    enable_recon = bool(model_cfg.get("enable_latent_reconstruction", has_recon_keys))
    enable_imp = (has_sd and ("imp_fusion.0.weight" in sd or "imp_gate" in sd))
    use_v3_tokens = (has_sd and "modal_tokens" in sd) or fusion_mode == "transformer"
    use_v3_xformer = (has_sd and "attn_norm1.weight" in sd) or fusion_mode == "transformer"
    use_v3_head = (has_sd and "fusion_head.4.weight" in sd) or fusion_mode == "transformer"
    return {
        "use_bev_pointnet": use_bev,
        "v3_pointnet": v3_pt,
        "enable_latent_reconstruction": enable_recon,
        "enable_imputation": enable_imp,
        "use_v3_modal_tokens": use_v3_tokens,
        "use_v3_transformer": use_v3_xformer,
        "use_v3_fusion_head": use_v3_head,
    }


def load_infera_model_from_dir(export_dir: Path, device: torch.device) -> nn.Module:
    """Load exported InferaMultiModalNet or InferaEnsembleWrapper (V1/V2/V3 & custom domains)."""
    model_cfg = json.loads((export_dir / "model_config.json").read_text(encoding="utf-8"))
    contract_path = export_dir / "model_contract.json"
    schema_path = export_dir / "sensor_schema.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8")) if contract_path.exists() else {}
    sensor_schema = json.loads(schema_path.read_text(encoding="utf-8")) if schema_path.exists() else {}
    pack = get_default_domain_registry().resolve_from_contract(contract, sensor_schema=sensor_schema)
    sensor_configs = pack.encoder_sensor_configs()

    raw_loaded = torch.load(export_dir / "model_state.pt", map_location=device, weights_only=True)
    num_classes = int(model_cfg.get("num_classes", len(pack.class_names) or len(CLASS_NAMES)))
    num_buckets = int(model_cfg.get("num_buckets", len(pack.output_buckets) or len(COUNT_BUCKETS)))

    if model_cfg.get("architecture") == "InferaEnsembleWrapper":
        state_dict = raw_loaded.get("members", raw_loaded) if isinstance(raw_loaded, dict) else raw_loaded
        members: List[nn.Module] = []
        weights: List[float] = []
        names: List[str] = []
        for m in model_cfg["members"]:
            mem_sd = _unwrap_state_dict(state_dict[m["name"]])
            fusion_mode = str(m["fusion_mode"])
            mem_cfg = {**model_cfg, **m}
            flags = _detect_checkpoint_flags(mem_sd, fusion_mode, mem_cfg, sensor_configs)
            net = InferaMultiModalNet(
                num_classes=num_classes,
                num_buckets=num_buckets,
                emb_dim=int(m["embedding_dim"]),
                fusion_mode=fusion_mode,
                use_pretrained_rgb=False,
                rgb_backbone=str(m["rgb_backbone"]),
                thermal_backbone=str(m["thermal_backbone"]),
                sensor_specs=sensor_configs,
                **flags,
            ).to(device)
            try:
                net.load_state_dict(mem_sd)
            except Exception as exc:
                _check_missing_torchvision_error(exc, [m.get("rgb_backbone", ""), m.get("thermal_backbone", "")])
                raise
            net.eval()
            members.append(net)
            weights.append(float(m["weight"]))
            names.append(str(m["name"]))
        model: nn.Module = InferaEnsembleWrapper(members, weights, names, sensor_order=pack.sensor_order).to(device)
        model.eval()
        return model

    unwrapped_sd = _unwrap_state_dict(raw_loaded)
    fusion_mode = str(model_cfg.get("fusion_mode", "gated"))
    flags = _detect_checkpoint_flags(unwrapped_sd, fusion_mode, model_cfg, sensor_configs)
    net = InferaMultiModalNet(
        num_classes=num_classes,
        num_buckets=num_buckets,
        emb_dim=int(model_cfg["embedding_dim"]),
        fusion_mode=fusion_mode,
        use_pretrained_rgb=False,
        rgb_backbone=str(model_cfg.get("rgb_backbone", "compact_cnn")),
        thermal_backbone=str(model_cfg.get("thermal_backbone", "compact_cnn")),
        sensor_specs=sensor_configs,
        **flags,
    ).to(device)
    try:
        net.load_state_dict(unwrapped_sd)
    except Exception as exc:
        _check_missing_torchvision_error(exc, [model_cfg.get("rgb_backbone", ""), model_cfg.get("thermal_backbone", "")])
        raise
    net.eval()
    return net
