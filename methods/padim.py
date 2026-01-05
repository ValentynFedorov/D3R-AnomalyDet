from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from utils import ensure_dir, imagenet_normalize


def _reduce_map(anomaly_map: torch.Tensor, mode: str = "max", topk_frac: float = 0.01) -> torch.Tensor:
    b = anomaly_map.size(0)
    flat = anomaly_map.view(b, -1)

    if mode == "mean":
        return flat.mean(dim=1)
    if mode == "max":
        return flat.max(dim=1).values
    if mode == "topk_mean":
        k = max(1, int(flat.size(1) * topk_frac))
        return flat.topk(k, dim=1).values.mean(dim=1)

    raise ValueError(f"Unknown reduction mode: {mode}")


def _resnet18_features(model, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return features from layer2 and layer3."""
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)

    x = model.layer1(x)
    f2 = model.layer2(x)
    f3 = model.layer3(f2)
    return f2, f3


@dataclass
class PaDiMConfig:
    img_size: int = 256
    embed_dim: int = 100
    cov_reg: float = 0.01
    seed: int = 42
    score_reduction: str = "max"
    use_cuda_for_inference: bool = True


class PaDiM:
    name = "padim_resnet18"

    def __init__(self, cfg: PaDiMConfig):
        self.cfg = cfg

        try:
            weights = ResNet18_Weights.DEFAULT
        except Exception:
            weights = None

        try:
            self.backbone = resnet18(weights=weights)
        except Exception as e:
            print(f"[{self.name}] WARNING: could not load pretrained ResNet18 weights ({e}). Using random init.")
            self.backbone = resnet18(weights=None)

        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.idx: Optional[np.ndarray] = None
        self.mu: Optional[np.ndarray] = None
        self.inv_cov: Optional[np.ndarray] = None

        self.mu_t: Optional[torch.Tensor] = None
        self.inv_cov_t: Optional[torch.Tensor] = None
        self.hw: Optional[Tuple[int, int]] = None

    def fit(self, train_loader, device: torch.device, out_dir: str) -> None:
        ensure_dir(out_dir)

        self.backbone = self.backbone.to(device)

        emb_list: List[np.ndarray] = []

        # Build embedding tensor over train set
        for imgs, _, _, _, _ in train_loader:
            imgs = imgs.to(device)
            imgs_n = imagenet_normalize(imgs)

            f2, f3 = _resnet18_features(self.backbone, imgs_n)
            f3u = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            emb = torch.cat([f2, f3u], dim=1)  # (B, C, H, W)

            if self.idx is None:
                c_total = emb.size(1)
                rs = np.random.RandomState(self.cfg.seed)
                self.idx = rs.choice(c_total, size=min(self.cfg.embed_dim, c_total), replace=False)

            emb = emb[:, self.idx, :, :]
            emb_list.append(emb.detach().cpu().numpy())

        emb_all = np.concatenate(emb_list, axis=0)  # (N, D, H, W)
        n, d, h, w = emb_all.shape
        self.hw = (h, w)

        # Reshape to (L, N, D)
        l = h * w
        emb_lnd = emb_all.reshape(n, d, l).transpose(2, 0, 1)

        mu = emb_lnd.mean(axis=1)  # (L, D)
        centered = emb_lnd - mu[:, None, :]

        cov = np.einsum("lnd,lne->lde", centered, centered) / max(1, (n - 1))
        cov = cov + self.cfg.cov_reg * np.eye(d, dtype=np.float32)[None, :, :]

        # Invert covariance per location
        inv_cov = np.linalg.inv(cov)

        self.mu = mu.astype(np.float32)
        self.inv_cov = inv_cov.astype(np.float32)

        # Save params
        np.savez_compressed(
            os.path.join(out_dir, "padim_stats.npz"),
            idx=self.idx.astype(np.int32),
            mu=self.mu,
            inv_cov=self.inv_cov,
            h=np.int32(h),
            w=np.int32(w),
        )

        # Cache tensors for inference
        if device.type == "cuda" and self.cfg.use_cuda_for_inference:
            self.mu_t = torch.from_numpy(self.mu).to(device)
            self.inv_cov_t = torch.from_numpy(self.inv_cov).to(device)
        else:
            self.mu_t = torch.from_numpy(self.mu)
            self.inv_cov_t = torch.from_numpy(self.inv_cov)

    @torch.no_grad()
    def predict(self, test_loader, device: torch.device) -> Dict[str, object]:
        self.backbone = self.backbone.to(device)
        self.backbone.eval()

        assert self.idx is not None and self.mu_t is not None and self.inv_cov_t is not None and self.hw is not None

        h, w = self.hw

        all_maps = []
        all_scores = []
        all_labels = []
        all_masks = []
        all_paths = []

        # Place stats on device if needed
        mu_t = self.mu_t.to(device)
        inv_cov_t = self.inv_cov_t.to(device)

        for imgs, labels, masks, _, paths in test_loader:
            imgs = imgs.to(device)
            imgs_n = imagenet_normalize(imgs)

            f2, f3 = _resnet18_features(self.backbone, imgs_n)
            f3u = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            emb = torch.cat([f2, f3u], dim=1)
            emb = emb[:, self.idx, :, :]  # (B, D, h, w)

            b, d, _, _ = emb.shape
            l = h * w

            x = emb.reshape(b, d, l).permute(0, 2, 1).contiguous()  # (B, L, D)
            diff = x - mu_t.unsqueeze(0)  # (B, L, D)

            # Mahalanobis distance per location
            dist = torch.einsum("bld,lde,ble->bl", diff, inv_cov_t, diff)  # (B, L)
            dist_map = dist.view(b, 1, h, w)

            # Upsample to input resolution
            dist_up = F.interpolate(dist_map, size=(self.cfg.img_size, self.cfg.img_size), mode="bilinear", align_corners=False)
            dist_up = dist_up[:, 0, :, :]

            scores = _reduce_map(dist_up, mode=self.cfg.score_reduction)

            all_maps.append(dist_up.detach().cpu().numpy())
            all_scores.append(scores.detach().cpu().numpy())
            all_labels.append(np.asarray(labels))
            all_masks.append(masks.detach().cpu().numpy())
            all_paths.extend(list(paths))

        maps = np.concatenate(all_maps, axis=0)
        scores = np.concatenate(all_scores, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        masks = np.concatenate(all_masks, axis=0)

        return {
            "pixel_maps": maps,
            "image_scores": scores,
            "labels": labels,
            "masks": masks,
            "paths": all_paths,
        }
