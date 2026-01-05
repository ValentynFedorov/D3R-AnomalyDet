from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16

from ad_model import ConvAutoencoder
from gradient_loss import gradient_loss
from utils import ensure_dir, imagenet_normalize


def _reduce_map(anomaly_map: torch.Tensor, mode: str = "max", topk_frac: float = 0.01) -> torch.Tensor:
    """Reduce (B,H,W) anomaly maps to (B,) image-level scores."""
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


class VGGPerceptualLoss(nn.Module):
    """Lightweight perceptual loss using frozen VGG16 features."""

    def __init__(self, layer_ids: Tuple[int, ...] = (3, 8, 15, 22)) -> None:
        super().__init__()

        try:
            weights = VGG16_Weights.DEFAULT
        except Exception:
            weights = None

        try:
            vgg_features = vgg16(weights=weights).features
        except Exception as e:
            print(f"[VGGPerceptualLoss] WARNING: could not load pretrained VGG16 weights ({e}). Using random init.")
            vgg_features = vgg16(weights=None).features

        max_id = max(layer_ids)
        self.vgg = vgg_features[: max_id + 1].eval()
        for p in self.vgg.parameters():
            p.requires_grad = False

        self.layer_ids = set(layer_ids)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # x,y in [0,1]
        x = imagenet_normalize(x)
        y = imagenet_normalize(y)

        loss = torch.tensor(0.0, device=x.device)
        for i, layer in enumerate(self.vgg):
            x = layer(x)
            y = layer(y)
            if i in self.layer_ids:
                loss = loss + F.l1_loss(x, y)
        return loss


@dataclass
class AEConfig:
    img_size: int = 256
    epochs: int = 50
    lr: float = 1e-3
    score_reduction: str = "max"  # mean | max | topk_mean
    amp: bool = True


class AutoencoderMSE:
    name = "ae_mse"

    def __init__(self, cfg: AEConfig):
        self.cfg = cfg
        self.model = ConvAutoencoder()

    def fit(self, train_loader, device: torch.device, out_dir: str) -> None:
        ensure_dir(out_dir)

        self.model = self.model.to(device)
        self.model.train()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        criterion = nn.MSELoss()

        amp_enabled = bool(self.cfg.amp and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        losses: List[float] = []
        for epoch in range(self.cfg.epochs):
            self.model.train()
            epoch_loss = 0.0

            for imgs, _, _, _, _ in train_loader:
                imgs = imgs.to(device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                    recon = self.model(imgs)
                    loss = criterion(recon, imgs)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                epoch_loss += loss.item() * imgs.size(0)

            epoch_loss /= len(train_loader.dataset)
            losses.append(epoch_loss)
            print(f"[{self.name}] Epoch {epoch + 1:03d}/{self.cfg.epochs} | loss={epoch_loss:.6f}")

        # Save weights
        ckpt = os.path.join(out_dir, "model.pth")
        torch.save(self.model.state_dict(), ckpt)

        # Plot loss
        plt.figure(figsize=(6, 4))
        plt.plot(range(1, self.cfg.epochs + 1), losses, marker="o")
        plt.xlabel("Epoch")
        plt.ylabel("MSE")
        plt.title("AE Training Loss (MSE)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "train_loss.png"), dpi=200)
        plt.close()

    @torch.no_grad()
    def predict(self, test_loader, device: torch.device) -> Dict[str, object]:
        self.model = self.model.to(device)
        self.model.eval()

        all_maps = []
        all_scores = []
        all_labels = []
        all_masks = []
        all_paths = []

        for imgs, labels, masks, _, paths in test_loader:
            imgs = imgs.to(device)
            recon = self.model(imgs)
            diff = torch.abs(imgs - recon).mean(dim=1)  # (B,H,W)

            scores = _reduce_map(diff, mode=self.cfg.score_reduction)

            all_maps.append(diff.detach().cpu().numpy())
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

    @torch.no_grad()
    def reconstruct(self, imgs: torch.Tensor, device: torch.device) -> torch.Tensor:
        self.model = self.model.to(device)
        self.model.eval()
        return self.model(imgs.to(device)).detach().cpu()


@dataclass
class AEPerceptualConfig(AEConfig):
    lambda_perc: float = 0.1
    percep_size: int = 128  # downsample to this size for VGG perceptual loss to fit small GPUs


class AutoencoderPerceptual:
    name = "ae_perceptual"

    def __init__(self, cfg: AEPerceptualConfig):
        self.cfg = cfg
        self.model = ConvAutoencoder()
        self.perc = VGGPerceptualLoss()

    def fit(self, train_loader, device: torch.device, out_dir: str) -> None:
        ensure_dir(out_dir)

        self.model = self.model.to(device)
        self.perc = self.perc.to(device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        mse = nn.MSELoss()

        amp_enabled = bool(self.cfg.amp and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        total_losses: List[float] = []
        mse_losses: List[float] = []
        perc_losses: List[float] = []

        for epoch in range(self.cfg.epochs):
            self.model.train()

            tot = 0.0
            tot_m = 0.0
            tot_p = 0.0

            for imgs, _, _, _, _ in train_loader:
                imgs = imgs.to(device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                    recon = self.model(imgs)
                    l_mse = mse(recon, imgs)

                    # Perceptual loss on downsampled images to reduce VRAM use
                    if self.cfg.percep_size and self.cfg.percep_size != self.cfg.img_size:
                        imgs_s = F.interpolate(imgs, size=(self.cfg.percep_size, self.cfg.percep_size), mode="bilinear", align_corners=False)
                        recon_s = F.interpolate(recon, size=(self.cfg.percep_size, self.cfg.percep_size), mode="bilinear", align_corners=False)
                    else:
                        imgs_s = imgs
                        recon_s = recon

                    l_perc = self.perc(recon_s, imgs_s)
                    loss = l_mse + self.cfg.lambda_perc * l_perc

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                bs = imgs.size(0)
                tot += float(loss.item()) * bs
                tot_m += float(l_mse.item()) * bs
                tot_p += float(l_perc.item()) * bs

            n = len(train_loader.dataset)
            total_losses.append(tot / n)
            mse_losses.append(tot_m / n)
            perc_losses.append(tot_p / n)

            print(
                f"[{self.name}] Epoch {epoch + 1:03d}/{self.cfg.epochs} | total={total_losses[-1]:.6f} | mse={mse_losses[-1]:.6f} | perc={perc_losses[-1]:.6f}"
            )

        ckpt = os.path.join(out_dir, "model.pth")
        torch.save(self.model.state_dict(), ckpt)

        # Plot losses
        plt.figure(figsize=(7, 4))
        plt.plot(total_losses, label="total")
        plt.plot(mse_losses, label="mse")
        plt.plot(perc_losses, label="perceptual")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("AE Training Loss (Perceptual)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "train_loss.png"), dpi=200)
        plt.close()

    @torch.no_grad()
    def predict(self, test_loader, device: torch.device) -> Dict[str, object]:
        self.model = self.model.to(device)
        self.model.eval()

        all_maps = []
        all_scores = []
        all_labels = []
        all_masks = []
        all_paths = []

        for imgs, labels, masks, _, paths in test_loader:
            imgs = imgs.to(device)
            recon = self.model(imgs)
            diff = torch.abs(imgs - recon).mean(dim=1)
            scores = _reduce_map(diff, mode=self.cfg.score_reduction)

            all_maps.append(diff.detach().cpu().numpy())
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

    @torch.no_grad()
    def reconstruct(self, imgs: torch.Tensor, device: torch.device) -> torch.Tensor:
        self.model = self.model.to(device)
        self.model.eval()
        return self.model(imgs.to(device)).detach().cpu()


@dataclass
class AEGradientConfig(AEConfig):
    lambda_grad: float = 1.0


class AutoencoderGradient:
    name = "ae_gradient"

    def __init__(self, cfg: AEGradientConfig):
        self.cfg = cfg
        self.model = ConvAutoencoder()

    def fit(self, train_loader, device: torch.device, out_dir: str) -> None:
        ensure_dir(out_dir)

        self.model = self.model.to(device)
        self.model.train()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        mse = nn.MSELoss()

        amp_enabled = bool(self.cfg.amp and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        total_losses: List[float] = []
        mse_losses: List[float] = []
        grad_losses: List[float] = []

        for epoch in range(self.cfg.epochs):
            self.model.train()

            tot = 0.0
            tot_m = 0.0
            tot_g = 0.0

            for imgs, _, _, _, _ in train_loader:
                imgs = imgs.to(device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                    recon = self.model(imgs)
                    l_mse = mse(recon, imgs)
                    l_grad = gradient_loss(recon, imgs)
                    loss = l_mse + self.cfg.lambda_grad * l_grad

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                bs = imgs.size(0)
                tot += float(loss.item()) * bs
                tot_m += float(l_mse.item()) * bs
                tot_g += float(l_grad.item()) * bs

            n = len(train_loader.dataset)
            total_losses.append(tot / n)
            mse_losses.append(tot_m / n)
            grad_losses.append(tot_g / n)

            print(
                f"[{self.name}] Epoch {epoch + 1:03d}/{self.cfg.epochs} | total={total_losses[-1]:.6f} | mse={mse_losses[-1]:.6f} | grad={grad_losses[-1]:.6f}"
            )

        ckpt = os.path.join(out_dir, "model.pth")
        torch.save(self.model.state_dict(), ckpt)

        plt.figure(figsize=(7, 4))
        plt.plot(total_losses, label="total")
        plt.plot(mse_losses, label="mse")
        plt.plot(grad_losses, label="gradient")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("AE Training Loss (Gradient-Enhanced)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "train_loss.png"), dpi=200)
        plt.close()

    @torch.no_grad()
    def predict(self, test_loader, device: torch.device) -> Dict[str, object]:
        self.model = self.model.to(device)
        self.model.eval()

        all_maps = []
        all_scores = []
        all_labels = []
        all_masks = []
        all_paths = []

        for imgs, labels, masks, _, paths in test_loader:
            imgs = imgs.to(device)
            recon = self.model(imgs)
            diff = torch.abs(imgs - recon).mean(dim=1)
            scores = _reduce_map(diff, mode=self.cfg.score_reduction)

            all_maps.append(diff.detach().cpu().numpy())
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

    @torch.no_grad()
    def reconstruct(self, imgs: torch.Tensor, device: torch.device) -> torch.Tensor:
        self.model = self.model.to(device)
        self.model.eval()
        return self.model(imgs.to(device)).detach().cpu()


@dataclass
class AEGradientPerceptualConfig(AEPerceptualConfig):
    lambda_grad: float = 0.5


class AutoencoderGradientPerceptual:
    name = "ae_grad_perc"

    def __init__(self, cfg: AEGradientPerceptualConfig):
        self.cfg = cfg
        self.model = ConvAutoencoder()
        self.perc = VGGPerceptualLoss()

    def fit(self, train_loader, device: torch.device, out_dir: str) -> None:
        ensure_dir(out_dir)

        self.model = self.model.to(device)
        self.perc = self.perc.to(device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.cfg.lr)
        mse = nn.MSELoss()

        amp_enabled = bool(self.cfg.amp and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

        total_losses: List[float] = []
        mse_losses: List[float] = []
        perc_losses: List[float] = []
        grad_losses: List[float] = []

        for epoch in range(self.cfg.epochs):
            self.model.train()

            tot = 0.0
            tot_m = 0.0
            tot_p = 0.0
            tot_g = 0.0

            for imgs, _, _, _, _ in train_loader:
                imgs = imgs.to(device)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                    recon = self.model(imgs)
                    l_mse = mse(recon, imgs)

                    if self.cfg.percep_size and self.cfg.percep_size != self.cfg.img_size:
                        imgs_s = F.interpolate(imgs, size=(self.cfg.percep_size, self.cfg.percep_size), mode="bilinear", align_corners=False)
                        recon_s = F.interpolate(recon, size=(self.cfg.percep_size, self.cfg.percep_size), mode="bilinear", align_corners=False)
                    else:
                        imgs_s = imgs
                        recon_s = recon

                    l_perc = self.perc(recon_s, imgs_s)
                    l_grad = gradient_loss(recon, imgs)

                    loss = l_mse + self.cfg.lambda_perc * l_perc + self.cfg.lambda_grad * l_grad

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                bs = imgs.size(0)
                tot += float(loss.item()) * bs
                tot_m += float(l_mse.item()) * bs
                tot_p += float(l_perc.item()) * bs
                tot_g += float(l_grad.item()) * bs

            n = len(train_loader.dataset)
            total_losses.append(tot / n)
            mse_losses.append(tot_m / n)
            perc_losses.append(tot_p / n)
            grad_losses.append(tot_g / n)

            print(
                f"[{self.name}] Epoch {epoch + 1:03d}/{self.cfg.epochs} | total={total_losses[-1]:.6f} | mse={mse_losses[-1]:.6f} | perc={perc_losses[-1]:.6f} | grad={grad_losses[-1]:.6f}"
            )

        ckpt = os.path.join(out_dir, "model.pth")
        torch.save(self.model.state_dict(), ckpt)

        plt.figure(figsize=(8, 4))
        plt.plot(total_losses, label="total")
        plt.plot(mse_losses, label="mse")
        plt.plot(perc_losses, label="perceptual")
        plt.plot(grad_losses, label="gradient")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("AE Training Loss (Grad+Perc)")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "train_loss.png"), dpi=200)
        plt.close()

    @torch.no_grad()
    def predict(self, test_loader, device: torch.device) -> Dict[str, object]:
        self.model = self.model.to(device)
        self.model.eval()

        all_maps = []
        all_scores = []
        all_labels = []
        all_masks = []
        all_paths = []

        for imgs, labels, masks, _, paths in test_loader:
            imgs = imgs.to(device)
            recon = self.model(imgs)
            diff = torch.abs(imgs - recon).mean(dim=1)
            scores = _reduce_map(diff, mode=self.cfg.score_reduction)

            all_maps.append(diff.detach().cpu().numpy())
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

    @torch.no_grad()
    def reconstruct(self, imgs: torch.Tensor, device: torch.device) -> torch.Tensor:
        self.model = self.model.to(device)
        self.model.eval()
        return self.model(imgs.to(device)).detach().cpu()
