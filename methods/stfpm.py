from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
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


def _resnet18_feats(model, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)

    f1 = model.layer1(x)
    f2 = model.layer2(f1)
    f3 = model.layer3(f2)
    return f1, f2, f3


@dataclass
class STFPMConfig:
    img_size: int = 256
    epochs: int = 30
    lr: float = 1e-4
    score_reduction: str = "max"
    amp: bool = True


class STFPM:
    name = "stfpm_resnet18"

    def __init__(self, cfg: STFPMConfig):
        self.cfg = cfg

        try:
            weights = ResNet18_Weights.DEFAULT
        except Exception:
            weights = None

        try:
            self.teacher = resnet18(weights=weights)
        except Exception as e:
            print(f"[{self.name}] WARNING: could not load pretrained ResNet18 weights ({e}). Using random init teacher.")
            self.teacher = resnet18(weights=None)

        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        # Student starts from scratch (random init)
        self.student = resnet18(weights=None)

    def fit(self, train_loader, device: torch.device, out_dir: str) -> None:
        ensure_dir(out_dir)

        self.teacher = self.teacher.to(device)
        self.student = self.student.to(device)
        self.student.train()

        optimizer = torch.optim.Adam(self.student.parameters(), lr=self.cfg.lr)
        criterion = nn.MSELoss()
        amp_enabled = bool(self.cfg.amp and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        losses: List[float] = []

        for epoch in range(self.cfg.epochs):
            self.student.train()
            epoch_loss = 0.0

            for imgs, _, _, _, _ in train_loader:
                imgs = imgs.to(device)
                imgs_n = imagenet_normalize(imgs)

                optimizer.zero_grad(set_to_none=True)

                with torch.no_grad():
                    t1, t2, t3 = _resnet18_feats(self.teacher, imgs_n)

                with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                    s1, s2, s3 = _resnet18_feats(self.student, imgs_n)
                    loss = criterion(s1, t1) + criterion(s2, t2) + criterion(s3, t3)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                epoch_loss += float(loss.item()) * imgs.size(0)

            epoch_loss /= len(train_loader.dataset)
            losses.append(epoch_loss)
            print(f"[{self.name}] Epoch {epoch + 1:03d}/{self.cfg.epochs} | loss={epoch_loss:.6f}")

        ckpt = os.path.join(out_dir, "student.pth")
        torch.save(self.student.state_dict(), ckpt)

        plt.figure(figsize=(6, 4))
        plt.plot(range(1, self.cfg.epochs + 1), losses, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("Feature MSE")
        plt.title("STFPM Training Loss")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "train_loss.png"), dpi=200)
        plt.close()

    @torch.no_grad()
    def predict(self, test_loader, device: torch.device) -> Dict[str, object]:
        self.teacher = self.teacher.to(device)
        self.student = self.student.to(device)
        self.teacher.eval()
        self.student.eval()

        all_maps = []
        all_scores = []
        all_labels = []
        all_masks = []
        all_paths = []

        for imgs, labels, masks, _, paths in test_loader:
            imgs = imgs.to(device)
            imgs_n = imagenet_normalize(imgs)

            t1, t2, t3 = _resnet18_feats(self.teacher, imgs_n)
            s1, s2, s3 = _resnet18_feats(self.student, imgs_n)

            # Layer-wise anomaly maps (mean squared diff across channels)
            m1 = (t1 - s1).pow(2).mean(dim=1, keepdim=True)
            m2 = (t2 - s2).pow(2).mean(dim=1, keepdim=True)
            m3 = (t3 - s3).pow(2).mean(dim=1, keepdim=True)

            # Upsample and aggregate
            m1u = F.interpolate(m1, size=(self.cfg.img_size, self.cfg.img_size), mode="bilinear", align_corners=False)
            m2u = F.interpolate(m2, size=(self.cfg.img_size, self.cfg.img_size), mode="bilinear", align_corners=False)
            m3u = F.interpolate(m3, size=(self.cfg.img_size, self.cfg.img_size), mode="bilinear", align_corners=False)

            amap = (m1u + m2u + m3u)[:, 0, :, :]
            scores = _reduce_map(amap, mode=self.cfg.score_reduction)

            all_maps.append(amap.detach().cpu().numpy())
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
