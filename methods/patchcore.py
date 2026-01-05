from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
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


def _resnet18_layer2(model, x: torch.Tensor) -> torch.Tensor:
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)

    x = model.layer1(x)
    x = model.layer2(x)  # (B, 128, H, W)
    return x


@dataclass
class PatchCoreConfig:
    img_size: int = 256
    max_memory_samples: int = 20000
    n_neighbors: int = 1
    seed: int = 42
    score_reduction: str = "max"


class PatchCoreLite:
    name = "patchcore_lite_resnet18"

    def __init__(self, cfg: PatchCoreConfig):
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

        self.memory: Optional[np.ndarray] = None
        self.nn: Optional[NearestNeighbors] = None
        self.hw: Optional[Tuple[int, int]] = None

    def fit(self, train_loader, device: torch.device, out_dir: str) -> None:
        ensure_dir(out_dir)

        self.backbone = self.backbone.to(device)
        rs = np.random.RandomState(self.cfg.seed)

        patches_list: List[np.ndarray] = []

        for imgs, _, _, _, _ in train_loader:
            imgs = imgs.to(device)
            imgs_n = imagenet_normalize(imgs)

            feat = _resnet18_layer2(self.backbone, imgs_n)
            feat = F.normalize(feat, p=2, dim=1)

            b, c, h, w = feat.shape
            self.hw = (h, w)

            patches = feat.permute(0, 2, 3, 1).reshape(-1, c)
            patches_list.append(patches.detach().cpu().numpy().astype(np.float32))

        all_patches = np.concatenate(patches_list, axis=0)

        if all_patches.shape[0] > self.cfg.max_memory_samples:
            idx = rs.choice(all_patches.shape[0], size=self.cfg.max_memory_samples, replace=False)
            all_patches = all_patches[idx]

        self.memory = all_patches
        self.nn = NearestNeighbors(n_neighbors=self.cfg.n_neighbors, algorithm="auto", metric="euclidean")
        self.nn.fit(self.memory)

        np.savez_compressed(os.path.join(out_dir, "memory_bank.npz"), memory=self.memory)

    @torch.no_grad()
    def predict(self, test_loader, device: torch.device) -> Dict[str, object]:
        self.backbone = self.backbone.to(device)
        self.backbone.eval()

        assert self.nn is not None and self.hw is not None
        h, w = self.hw

        all_maps = []
        all_scores = []
        all_labels = []
        all_masks = []
        all_paths = []

        for imgs, labels, masks, _, paths in test_loader:
            imgs = imgs.to(device)
            imgs_n = imagenet_normalize(imgs)

            feat = _resnet18_layer2(self.backbone, imgs_n)
            feat = F.normalize(feat, p=2, dim=1)

            b, c, _, _ = feat.shape
            patches = feat.permute(0, 2, 3, 1).reshape(b, h * w, c).detach().cpu().numpy().astype(np.float32)

            # Compute kNN distance per patch on CPU
            dist_maps = []
            for i in range(b):
                dists, _ = self.nn.kneighbors(patches[i], return_distance=True)
                d = dists.mean(axis=1)  # (L,)
                dist_maps.append(d.reshape(h, w))

            dist_maps = np.stack(dist_maps, axis=0).astype(np.float32)  # (B,h,w)

            # Upsample to input size
            dist_t = torch.from_numpy(dist_maps).unsqueeze(1)  # (B,1,h,w)
            dist_up = F.interpolate(dist_t, size=(self.cfg.img_size, self.cfg.img_size), mode="bilinear", align_corners=False)
            dist_up = dist_up[:, 0, :, :]

            scores = _reduce_map(dist_up, mode=self.cfg.score_reduction)

            all_maps.append(dist_up.numpy())
            all_scores.append(scores.numpy())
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
