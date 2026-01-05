import random
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import torch


PathLike = Union[str, Path]


def ensure_dir(path: PathLike) -> str:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return str(p)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def imagenet_normalize(x: torch.Tensor) -> torch.Tensor:
    """Normalize a batch of images in [0,1] with ImageNet mean/std."""
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def to_numpy_hwc01(img_chw: torch.Tensor) -> np.ndarray:
    """(C,H,W) torch in [0,1] -> (H,W,C) float32 numpy in [0,1]."""
    return img_chw.detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)


def minmax_norm(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = x.astype(np.float32)
    mn = float(x.min())
    mx = float(x.max())
    return (x - mn) / (mx - mn + eps)


def make_heatmap(map01: np.ndarray) -> np.ndarray:
    """map01: (H,W) float in [0,1] -> (H,W,3) RGB float in [0,1]."""
    heatmap = cv2.applyColorMap(np.uint8(255 * map01), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return heatmap.astype(np.float32) / 255.0


def overlay_heatmap(img_rgb01: np.ndarray, map01: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heatmap = make_heatmap(map01)
    return (1.0 - alpha) * img_rgb01 + alpha * heatmap
