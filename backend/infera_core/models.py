"""INFERA PyTorch multimodal encoders, gated fusion network, ensemble wrapper, and calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from infera_core.constants import CLASS_NAMES, COUNT_BUCKETS, SENSOR_ORDER

try:
    import torchvision
    HAS_TORCHVISION = True
except Exception:
    torchvision = None  # type: ignore[assignment]
    HAS_TORCHVISION = False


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
    """Supports MobileNetV3-Small, ResNet18, DenseNet121, EfficientNet-B0, or lightweight fallbacks."""

    def __init__(self, emb_dim: int, use_pretrained: bool = False, backbone_type: str = "auto"):
        super().__init__()
        self.using_pretrained_arch = False
        self.backbone_name = "compact_cnn"
        self._frozen_prefix: List[nn.Module] = []
        target = "mobilenet_v3_small" if backbone_type == "auto" else backbone_type

        if HAS_TORCHVISION and target in ("mobilenet_v3_small", "resnet18", "densenet121", "efficientnet_b0"):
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

        if target in ("resnet18", "mini_resnet"):
            self.backbone = MiniResNetEncoder(3, emb_dim)
            self.backbone_name = "mini_resnet"
        elif target in ("densenet121", "mini_densenet"):
            self.backbone = MiniDenseEncoder(3, emb_dim)
            self.backbone_name = "mini_densenet"
        else:
            self.backbone = CompactCNNEncoder(3, emb_dim)
            self.backbone_name = "compact_cnn"
        self.proj = nn.Identity()

    def set_backbone_frozen(self, frozen: bool) -> None:
        for mod in self._frozen_prefix:
            for p in mod.parameters():
                p.requires_grad = not frozen

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))


class ThermalEncoder(nn.Module):
    """1-channel Thermal IR encoder matching notebook checkpoint keys."""

    def __init__(self, emb_dim: int, use_pretrained: bool = False, backbone_type: str = "compact_cnn"):
        super().__init__()
        self.backbone_name = "compact_cnn"
        self._frozen_prefix: List[nn.Module] = []
        if backbone_type == "resnet18_avgconv" and HAS_TORCHVISION:
            try:
                w = torchvision.models.ResNet18_Weights.DEFAULT if use_pretrained else None
                m = torchvision.models.resnet18(weights=w)
                old_conv = m.conv1
                new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=old_conv.kernel_size, stride=old_conv.stride, padding=old_conv.padding, bias=False)
                with torch.no_grad():
                    new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
                m.conv1 = new_conv
                in_f = m.fc.in_features
                m.fc = nn.Identity()
                self._frozen_prefix = [m.bn1, m.layer1, m.layer2, m.layer3]
                self.set_backbone_frozen(True)
                self.backbone = m
                self.proj = nn.Sequential(nn.Dropout(0.15), nn.Linear(in_f, emb_dim), nn.LayerNorm(emb_dim))
                self.backbone_name = "resnet18_avgconv"
                return
            except Exception:
                pass
        if backbone_type in ("resnet18_avgconv", "mini_resnet_1ch"):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.backbone(x))


class PointSetEncoder(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 64), nn.LayerNorm(64), nn.ReLU(inplace=True),
            nn.Linear(64, 128), nn.LayerNorm(128), nn.ReLU(inplace=True),
        )
        self.proj = nn.Sequential(nn.Linear(256, emb_dim), nn.LayerNorm(emb_dim))

    def forward(self, pts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        feat = self.mlp(pts)
        m = mask.unsqueeze(-1)
        denom = m.sum(dim=1).clamp_min(1.0)
        mean_pool = (feat * m).sum(dim=1) / denom
        masked_feat = feat.masked_fill(m < 0.5, -1e4)
        max_pool = masked_feat.max(dim=1).values
        max_pool = torch.where(m.sum(dim=1) > 0, max_pool, torch.zeros_like(max_pool))
        return self.proj(torch.cat([mean_pool, max_pool], dim=-1))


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


class InferaMultiModalNet(nn.Module):
    """Reliability-gated multimodal network matching exported Kaggle checkpoints."""

    def __init__(
        self,
        num_classes: int = len(CLASS_NAMES),
        num_buckets: int = len(COUNT_BUCKETS),
        emb_dim: int = 128,
        fusion_mode: str = "gated",
        use_pretrained_rgb: bool = False,
        rgb_backbone: str = "auto",
        thermal_backbone: str = "compact_cnn",
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_buckets = num_buckets
        self.emb_dim = emb_dim
        self.fusion_mode = fusion_mode

        self.encoders = nn.ModuleDict({
            "rgb": RGBEncoder(emb_dim, use_pretrained=use_pretrained_rgb, backbone_type=rgb_backbone),
            "thermal": ThermalEncoder(emb_dim, use_pretrained=use_pretrained_rgb, backbone_type=thermal_backbone),
            "lidar": PointSetEncoder(4, emb_dim),
            "radar_cmht": PointSetEncoder(4, emb_dim),
            "imu": IMUEncoder(6, emb_dim),
            "gps": GPSEncoder(4, emb_dim),
        })
        self.rgb_backbone = self.encoders["rgb"].backbone_name
        self.thermal_backbone = self.encoders["thermal"].backbone_name
        self.branch_heads = nn.ModuleDict({
            s: nn.Linear(emb_dim, num_classes * num_buckets) for s in SENSOR_ORDER
        })
        self.gate_nets = nn.ModuleDict({
            s: nn.Sequential(nn.Linear(emb_dim + 4 + 1, 32), nn.ReLU(inplace=True), nn.Linear(32, 1))
            for s in SENSOR_ORDER
        })
        self.proj_nets = nn.ModuleDict({
            s: nn.Linear(emb_dim, emb_dim) for s in SENSOR_ORDER
        })

        if fusion_mode == "concat_mlp":
            self.concat_fuse = nn.Sequential(
                nn.Linear(emb_dim * len(SENSOR_ORDER), emb_dim * 2),
                nn.ReLU(inplace=True),
                nn.Dropout(0.15),
                nn.Linear(emb_dim * 2, emb_dim),
                nn.LayerNorm(emb_dim),
            )
        elif fusion_mode == "attention":
            self.attn = nn.MultiheadAttention(embed_dim=emb_dim, num_heads=4, batch_first=True, dropout=0.1)
            self.attn_norm = nn.LayerNorm(emb_dim)

        self.fusion_head = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(emb_dim, num_classes * num_buckets),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        B = batch["rgb"].shape[0]
        raw_embs = {
            "rgb": self.encoders["rgb"](batch["rgb"]),
            "thermal": self.encoders["thermal"](batch["thermal"]),
            "lidar": self.encoders["lidar"](batch["lidar_pts"], batch["lidar_mask"]),
            "radar_cmht": self.encoders["radar_cmht"](batch["radar_pts"], batch["radar_mask"]),
            "imu": self.encoders["imu"](batch["imu_seq"]),
            "gps": self.encoders["gps"](batch["gps_vec"]),
        }

        avail = batch["avail_mask"]
        sync_elig = batch["sync_elig"]
        quality = batch["quality"]
        delta_t = batch["delta_t"]
        hfeats = batch["health_feats"]

        branch_logits = {}
        raw_gates = []
        proj_embs = []
        for idx, s in enumerate(SENSOR_ORDER):
            z = raw_embs[s]
            branch_logits[s] = self.branch_heads[s](z).view(B, self.num_classes, self.num_buckets)
            g_in = torch.cat([z, hfeats[:, idx, :], delta_t[:, idx:idx + 1]], dim=-1)
            g_learned = torch.sigmoid(self.gate_nets[s](g_in)).squeeze(-1)
            g_m = avail[:, idx] * sync_elig[:, idx] * quality[:, idx] * g_learned
            raw_gates.append(g_m)
            proj_embs.append(self.proj_nets[s](z) * avail[:, idx:idx + 1])

        gates = torch.stack(raw_gates, dim=1)
        denom = gates.sum(dim=1, keepdim=True)
        has_evidence = (avail * (sync_elig > 0).float()).sum(dim=1) > 0
        alphas = torch.where(denom > 1e-6, gates / denom.clamp_min(1e-6), torch.zeros_like(gates))

        stacked_proj = torch.stack(proj_embs, dim=1)
        if self.fusion_mode == "concat_mlp":
            z_fused = self.concat_fuse(stacked_proj.reshape(B, -1))
        elif self.fusion_mode == "attention":
            pad_mask = (avail * (sync_elig > 0).float()) < 0.5
            safe_pad = pad_mask.clone()
            safe_pad[~has_evidence, 0] = False
            attn_out, _ = self.attn(stacked_proj, stacked_proj, stacked_proj, key_padding_mask=safe_pad)
            z_fused = (self.attn_norm(attn_out) * alphas.unsqueeze(-1)).sum(dim=1)
        else:
            z_fused = (stacked_proj * alphas.unsqueeze(-1)).sum(dim=1)

        logits = self.fusion_head(z_fused).view(B, self.num_classes, self.num_buckets)
        logits = torch.where(has_evidence[:, None, None], logits, torch.zeros_like(logits))
        return {
            "logits": logits,
            "branch_logits": branch_logits,
            "alphas": alphas,
            "gates": gates,
            "has_evidence": has_evidence,
            "proj_embs": {s: proj_embs[idx] for idx, s in enumerate(SENSOR_ORDER)},
            "z_fused": z_fused,
        }


class InferaEnsembleWrapper(nn.Module):
    """Weighted multimodal ensemble wrapper matching exported model_export/ packages."""

    def __init__(self, members: List[nn.Module], weights: Sequence[float], member_names: Sequence[str]):
        super().__init__()
        self.members = nn.ModuleList(members)
        w = torch.tensor(list(weights), dtype=torch.float32)
        w = w / w.sum().clamp_min(1e-8)
        self.register_buffer("weights", w)
        self.member_names = list(member_names)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        p_mix = None
        alphas_mix = None
        gates_mix = None
        has_ev = None
        branch_pmix: Dict[str, Optional[torch.Tensor]] = {s: None for s in SENSOR_ORDER}
        proj_mix: Dict[str, Optional[torch.Tensor]] = {s: None for s in SENSOR_ORDER}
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
            for s in SENSOR_ORDER:
                bp = F.softmax(out["branch_logits"][s], dim=-1) * wk
                branch_pmix[s] = bp if branch_pmix[s] is None else (branch_pmix[s] + bp)
                pe = out.get("proj_embs", {}).get(s)
                if pe is not None:
                    weighted_pe = pe * wk
                    proj_mix[s] = weighted_pe if proj_mix[s] is None else (proj_mix[s] + weighted_pe)
            zf = out.get("z_fused")
            if zf is not None:
                weighted_zf = zf * wk
                z_fused_mix = weighted_zf if z_fused_mix is None else (z_fused_mix + weighted_zf)

        assert p_mix is not None and has_ev is not None
        ens_logits = torch.log(p_mix.clamp_min(1e-7))
        ens_logits = torch.where(has_ev[:, None, None], ens_logits, torch.zeros_like(ens_logits))
        return {
            "logits": ens_logits,
            "branch_logits": {
                s: torch.log(branch_pmix[s].clamp_min(1e-7))  # type: ignore[union-attr]
                for s in SENSOR_ORDER
            },
            "member_probs": torch.stack(member_probs_list, dim=0),
            "alphas": alphas_mix,
            "gates": gates_mix,
            "has_evidence": has_ev,
            "proj_embs": {s: proj_mix[s] for s in SENSOR_ORDER if proj_mix[s] is not None},
            "z_fused": z_fused_mix,
        }


def apply_temperature(logits_np: np.ndarray, temperature: float) -> np.ndarray:
    """Apply positive scalar temperature scaling to class-bucket logits."""
    scaled = logits_np / max(float(temperature), 0.05)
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
) -> tuple[Dict[str, Optional[float]], Dict[str, Any]]:
    """
    Compute per-sensor branch disagreement against the fused posterior plus honest
    ensemble epistemic/aleatoric decomposition (returning null when single-model).
    """
    total_h = float(compute_scene_uncertainty(cal_probs[None])[0])
    active_sensors = [s for s in SENSOR_ORDER if bool(sensor_health.get(s, {}).get("available", False))]

    branch_disagreements: Dict[str, Optional[float]] = {}
    weighted_conflict = 0.0
    max_conflict = -1.0
    conflict_sensor: Optional[str] = None

    for idx, s in enumerate(SENSOR_ORDER):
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
            member_entropies = compute_scene_uncertainty(member_probs)
            aleatoric_raw = float(member_entropies.mean())
            epistemic_raw = max(0.0, total_h - aleatoric_raw)
            aleatoric = round(aleatoric_raw, 4)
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


def load_infera_model_from_dir(export_dir: Path, device: torch.device) -> nn.Module:
    """Load exported InferaMultiModalNet or InferaEnsembleWrapper from an artifact directory cleanly."""
    model_cfg = json.loads((export_dir / "model_config.json").read_text(encoding="utf-8"))
    raw_loaded = torch.load(export_dir / "model_state.pt", map_location=device, weights_only=True)
    num_classes = int(model_cfg.get("num_classes", len(CLASS_NAMES)))
    num_buckets = int(model_cfg.get("num_buckets", len(COUNT_BUCKETS)))

    if model_cfg.get("architecture") == "InferaEnsembleWrapper":
        state_dict = raw_loaded.get("members", raw_loaded) if isinstance(raw_loaded, dict) else raw_loaded
        members: List[nn.Module] = []
        weights: List[float] = []
        names: List[str] = []
        for m in model_cfg["members"]:
            net = InferaMultiModalNet(
                num_classes=num_classes,
                num_buckets=num_buckets,
                emb_dim=int(m["embedding_dim"]),
                fusion_mode=str(m["fusion_mode"]),
                use_pretrained_rgb=False,
                rgb_backbone=str(m["rgb_backbone"]),
                thermal_backbone=str(m["thermal_backbone"]),
            ).to(device)
            try:
                net.load_state_dict(_unwrap_state_dict(state_dict[m["name"]]))
            except Exception as exc:
                if not HAS_TORCHVISION and str(m.get("rgb_backbone", "")).lower() in ("mobilenet_v3_small", "resnet18", "densenet121", "efficientnet_b0"):
                    raise RuntimeError(f"Checkpoint backbone '{m.get('rgb_backbone')}' requires 'torchvision' installed: {exc}") from exc
                raise
            net.eval()
            members.append(net)
            weights.append(float(m["weight"]))
            names.append(str(m["name"]))
        model: nn.Module = InferaEnsembleWrapper(members, weights, names).to(device)
        model.eval()
        return model

    net = InferaMultiModalNet(
        num_classes=num_classes,
        num_buckets=num_buckets,
        emb_dim=int(model_cfg["embedding_dim"]),
        fusion_mode=str(model_cfg.get("fusion_mode", "gated")),
        use_pretrained_rgb=False,
        rgb_backbone=str(model_cfg.get("rgb_backbone", "compact_cnn")),
        thermal_backbone=str(model_cfg.get("thermal_backbone", "compact_cnn")),
    ).to(device)
    try:
        net.load_state_dict(_unwrap_state_dict(raw_loaded))
    except Exception as exc:
        if not HAS_TORCHVISION and str(model_cfg.get("rgb_backbone", "")).lower() in ("mobilenet_v3_small", "resnet18", "densenet121", "efficientnet_b0"):
            raise RuntimeError(f"Checkpoint backbone '{model_cfg.get('rgb_backbone')}' requires 'torchvision' installed: {exc}") from exc
        raise
    net.eval()
    return net
