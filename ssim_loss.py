from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F


@lru_cache(maxsize=128)
def _gaussian_1d(window_size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / (g.sum() + 1e-8)
    return g


def _gaussian_window(window_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    g = _gaussian_1d(window_size, float(sigma)).to(device=device, dtype=dtype)
    # Outer product -> 2D window
    w2d = (g.view(1, 1, 1, -1) * g.view(1, 1, -1, 1)).contiguous()  # (1,1,ws,ws)
    return w2d


def ssim_loss(
    x: torch.Tensor,
    y: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    val_range: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Differentiable SSIM loss.

    Minimizing this is equivalent to maximizing SSIM.

    Args:
        x, y: (B,C,H,W) in [0,1]

    Returns:
        scalar loss in [0,2] approximately (typical near 0 for similar images)
    """

    # SSIM needs stable stats; under AMP tensors may be float16.
    x = x.float()
    y = y.float()

    b, c, _, _ = x.shape

    window = _gaussian_window(window_size, sigma, device=x.device, dtype=x.dtype)
    window = window.expand(c, 1, window_size, window_size)

    mu1 = F.conv2d(x, window, padding=window_size // 2, groups=c)
    mu2 = F.conv2d(y, window, padding=window_size // 2, groups=c)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(x * x, window, padding=window_size // 2, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(y * y, window, padding=window_size // 2, groups=c) - mu2_sq
    sigma12 = F.conv2d(x * y, window, padding=window_size // 2, groups=c) - mu1_mu2

    c1 = (0.01 * val_range) ** 2
    c2 = (0.03 * val_range) ** 2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)

    ssim_map = num / (den + eps)

    # Convert to loss
    return 1.0 - ssim_map.mean()
