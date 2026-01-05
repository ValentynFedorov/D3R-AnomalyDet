from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ad_model import ConvAutoencoder
from ssim_loss import ssim_loss
from utils import ensure_dir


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


def fft_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Spectral loss via FFT magnitude difference.

    Uses rfft2 and compares magnitude spectra (L1).
    pred/target expected in [0,1].

    Note: when training with AMP, tensors may be float16. FFT over complex-half can be
    problematic/experimental, so we upcast to float32 explicitly.
    """
    pred = pred.float()
    target = target.float()

    pred_fft = torch.fft.rfft2(pred, norm="ortho")
    target_fft = torch.fft.rfft2(target, norm="ortho")

    pred_mag = torch.abs(pred_fft)
    target_mag = torch.abs(target_fft)

    return F.l1_loss(pred_mag, target_mag)


def corrupt_batch(
    imgs: torch.Tensor,
    p: float = 0.5,
    max_defects: int = 3,
    min_size: int = 5,
    max_size: int = 24,
    cutpaste_prob: float = 0.35,
    noise_prob: float = 0.35,
    rect_prob: float = 0.30,
    noise_sigma: float = 0.2,
) -> torch.Tensor:
    """Create synthetic anomalies on a batch (self-supervised denoising/inpainting).

    This function operates purely in torch so it can run on GPU.

    Corruptions:
      - rect: fill random rectangles with 0 or 1
      - noise: add gaussian noise inside a patch
      - cutpaste: paste a patch from another image in the batch

    Args:
        imgs: (B,C,H,W) in [0,1]
    Returns:
        corrupted imgs (same shape)
    """
    b, c, h, w = imgs.shape
    out = imgs.clone()

    # Normalize probabilities
    probs = torch.tensor([rect_prob, noise_prob, cutpaste_prob], device=imgs.device, dtype=torch.float32)
    probs = probs / (probs.sum() + 1e-8)

    for i in range(b):
        if torch.rand((), device=imgs.device) > p:
            continue

        n_def = int(torch.randint(1, max_defects + 1, (1,), device=imgs.device).item())
        for _ in range(n_def):
            # Choose corruption type
            t = int(torch.multinomial(probs, num_samples=1).item())  # 0=rect,1=noise,2=cutpaste

            dx = int(torch.randint(min_size, max_size + 1, (1,), device=imgs.device).item())
            dy = int(torch.randint(min_size, max_size + 1, (1,), device=imgs.device).item())
            x0 = int(torch.randint(0, max(1, w - dx), (1,), device=imgs.device).item())
            y0 = int(torch.randint(0, max(1, h - dy), (1,), device=imgs.device).item())

            if t == 0:
                # Rectangle (black/white)
                color = float(torch.randint(0, 2, (1,), device=imgs.device).item())
                out[i, :, y0 : y0 + dy, x0 : x0 + dx] = color

            elif t == 1:
                # Gaussian noise patch
                patch = out[i, :, y0 : y0 + dy, x0 : x0 + dx]
                noise = noise_sigma * torch.randn_like(patch)
                patch = torch.clamp(patch + noise, 0.0, 1.0)
                out[i, :, y0 : y0 + dy, x0 : x0 + dx] = patch

            else:
                # CutPaste patch from another image in batch
                j = int(torch.randint(0, b, (1,), device=imgs.device).item())
                src = imgs[j, :, y0 : y0 + dy, x0 : x0 + dx]
                out[i, :, y0 : y0 + dy, x0 : x0 + dx] = src

    return out


@dataclass
class D3RConfig:
    img_size: int = 256
    epochs: int = 50
    lr: float = 1e-3
    score_reduction: str = "max"
    amp: bool = True

    # corruption
    p_corrupt: float = 0.5
    max_defects: int = 3
    min_size: int = 5
    max_size: int = 24

    # loss weights
    fft_weight: float = 0.0
    ssim_weight: float = 0.0

    # SSIM params
    ssim_window: int = 11
    ssim_sigma: float = 1.5


class D3RNet:
    """Dual-domain denoising reconstruction (D3R-Net).

    Train: input = synthetically corrupted good images, target = clean images.
    Test:  input = real test images, output = healed reconstruction.
          anomaly map = |input - recon|.

    With fft_weight>0, adds spectral loss in Fourier domain.
    """

    def __init__(self, cfg: D3RConfig, name: str):
        self.cfg = cfg
        self.name = name
        self.model = ConvAutoencoder()

    def _save_healing_demo(self, train_loader, device: torch.device, out_dir: str) -> None:
        """Save a small figure demonstrating synthetic corruption -> reconstruction -> clean target."""
        try:
            batch = next(iter(train_loader))
        except Exception:
            return

        clean_imgs = batch[0].to(device)
        clean_imgs = clean_imgs[:4]

        # Force corruption for visualization
        corrupted = corrupt_batch(
            clean_imgs,
            p=1.0,
            max_defects=self.cfg.max_defects,
            min_size=self.cfg.min_size,
            max_size=self.cfg.max_size,
        )

        self.model.eval()
        with torch.no_grad():
            recon = self.model(corrupted)

        # Move to CPU
        clean = clean_imgs.detach().cpu()
        corr = corrupted.detach().cpu()
        rec = recon.detach().cpu()

        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(clean.size(0), 3, figsize=(10, 3 * clean.size(0)))
        if clean.size(0) == 1:
            axes = np.expand_dims(axes, 0)

        for i in range(clean.size(0)):
            a0, a1, a2 = axes[i]
            a0.imshow(clean[i].permute(1, 2, 0).clamp(0, 1))
            a0.set_title("Clean target")
            a1.imshow(corr[i].permute(1, 2, 0).clamp(0, 1))
            a1.set_title("Corrupted input")
            a2.imshow(rec[i].permute(1, 2, 0).clamp(0, 1))
            a2.set_title("Reconstruction")

            for ax in (a0, a1, a2):
                ax.axis("off")

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "healing_demo.png"), dpi=300)
        plt.close(fig)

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
        fft_losses: List[float] = []
        ssim_losses: List[float] | None = [] if self.cfg.ssim_weight > 0 else None

        print(f"[{self.name}] Starting training (D3R) ...")
        for epoch in range(self.cfg.epochs):
            self.model.train()

            tot = 0.0
            tot_m = 0.0
            tot_f = 0.0
            tot_s = 0.0

            for clean_imgs, _, _, _, _ in train_loader:
                clean_imgs = clean_imgs.to(device)

                # self-supervised corruption (input), clean target
                inp = corrupt_batch(
                    clean_imgs,
                    p=self.cfg.p_corrupt,
                    max_defects=self.cfg.max_defects,
                    min_size=self.cfg.min_size,
                    max_size=self.cfg.max_size,
                )

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                    recon = self.model(inp)
                    l_mse = mse(recon, clean_imgs)
                    l_fft = (
                        fft_loss(recon, clean_imgs)
                        if self.cfg.fft_weight > 0
                        else torch.tensor(0.0, device=device, dtype=torch.float32)
                    )
                    l_ssim = (
                        ssim_loss(
                            recon,
                            clean_imgs,
                            window_size=self.cfg.ssim_window,
                            sigma=self.cfg.ssim_sigma,
                            val_range=1.0,
                        )
                        if self.cfg.ssim_weight > 0
                        else torch.tensor(0.0, device=device, dtype=torch.float32)
                    )

                    loss = l_mse + self.cfg.fft_weight * l_fft + self.cfg.ssim_weight * l_ssim

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                bs = clean_imgs.size(0)
                tot += float(loss.item()) * bs
                tot_m += float(l_mse.item()) * bs
                tot_f += float(l_fft.item()) * bs
                tot_s += float(l_ssim.item()) * bs

            n = len(train_loader.dataset)
            total_losses.append(tot / n)
            mse_losses.append(tot_m / n)
            fft_losses.append(tot_f / n)
            if ssim_losses is not None:
                ssim_losses.append(tot_s / n)

            if (epoch + 1) % 5 == 0 or epoch == 0 or (epoch + 1) == self.cfg.epochs:
                msg = (
                    f"[{self.name}] Epoch {epoch + 1:03d}/{self.cfg.epochs} | total={total_losses[-1]:.6f} | mse={mse_losses[-1]:.6f}"
                )
                if self.cfg.fft_weight > 0:
                    msg += f" | fft={fft_losses[-1]:.6f}"
                if ssim_losses is not None:
                    msg += f" | ssim={ssim_losses[-1]:.6f}"
                print(msg)

        ckpt = os.path.join(out_dir, "model.pth")
        torch.save(self.model.state_dict(), ckpt)

        # Methods-section figure: demonstrate synthetic corruption (self-supervised) and healing
        self._save_healing_demo(train_loader, device, out_dir)

        # Plot loss curves
        plt.figure(figsize=(8, 4))
        plt.plot(total_losses, label="total")
        plt.plot(mse_losses, label="mse")
        if self.cfg.fft_weight > 0:
            plt.plot(fft_losses, label="fft")
        if ssim_losses is not None:
            plt.plot(ssim_losses, label="ssim")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title(f"D3R Training Loss ({self.name})")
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

            # anomaly map: spatial residual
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


def make_d3r_mse(cfg: D3RConfig) -> D3RNet:
    cfg = D3RConfig(**{**cfg.__dict__, "fft_weight": 0.0, "ssim_weight": 0.0})
    return D3RNet(cfg=cfg, name="d3r_mse")


def make_d3r_fft(cfg: D3RConfig, fft_weight: float = 0.2) -> D3RNet:
    cfg = D3RConfig(**{**cfg.__dict__, "fft_weight": float(fft_weight), "ssim_weight": 0.0})
    return D3RNet(cfg=cfg, name="d3r_fft")


def make_d3r_fft_ssim(cfg: D3RConfig, fft_weight: float = 0.2, ssim_weight: float = 0.5) -> D3RNet:
    cfg = D3RConfig(
        **{
            **cfg.__dict__,
            "fft_weight": float(fft_weight),
            "ssim_weight": float(ssim_weight),
        }
    )
    return D3RNet(cfg=cfg, name="d3r_fft_ssim")
