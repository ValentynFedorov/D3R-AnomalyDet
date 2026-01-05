from __future__ import annotations

import argparse
import csv
import os
from glob import glob
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
import torchvision.transforms as T

from ad_model import ConvAutoencoder
from utils import ensure_dir, get_device, minmax_norm, overlay_heatmap, to_numpy_hwc01


def _load_image_rgb_tensor(path: str, img_size: int) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    tfm = T.Compose([T.Resize((img_size, img_size)), T.ToTensor()])
    return tfm(img)


def _mask_path(data_root: str, category: str, defect_type: str, img_path: str) -> str:
    # test/<defect_type>/<name>.png -> ground_truth/<defect_type>/<name>_mask.png
    base = os.path.basename(img_path)
    stem, ext = os.path.splitext(base)
    return os.path.join(data_root, category, "ground_truth", defect_type, stem + "_mask" + ext)


def _load_mask_tensor(mask_path: str, img_size: int) -> np.ndarray:
    m = Image.open(mask_path).convert("L")
    tfm = T.Compose([T.Resize((img_size, img_size), interpolation=T.InterpolationMode.NEAREST), T.ToTensor()])
    mt = tfm(m)[0].numpy()
    return (mt > 0.5).astype(np.float32)


@torch.no_grad()
def _infer(model: torch.nn.Module, img_bchw: torch.Tensor, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    img_bchw = img_bchw.to(device)
    recon = model(img_bchw)

    # anomaly map
    diff = torch.abs(img_bchw - recon).mean(dim=1)  # (B,H,W)

    img_np = to_numpy_hwc01(img_bchw[0].detach().cpu())
    rec_np = to_numpy_hwc01(recon[0].detach().cpu())
    diff_np = diff[0].detach().cpu().numpy().astype(np.float32)
    diff01 = minmax_norm(diff_np)
    ov = overlay_heatmap(img_np, diff01, alpha=0.4)
    ov = np.clip(ov, 0.0, 1.0)

    return img_np, rec_np, diff01, ov


def _select_paths(paths: List[str], n: int, mode: str, seed: int) -> List[str]:
    paths = list(paths)
    paths.sort()
    if n <= 0:
        return []
    if len(paths) <= n:
        return paths

    if mode == "first":
        return paths[:n]

    rng = np.random.RandomState(seed)
    if mode == "random":
        idx = rng.choice(len(paths), size=n, replace=False)
        return [paths[i] for i in idx]

    raise ValueError(f"Unknown selection mode: {mode}")


def save_grid(
    out_path: str,
    defect_type: str,
    items: List[Dict[str, object]],
) -> None:
    if not items:
        return

    n = len(items)
    cols = 5
    fig, axes = plt.subplots(n, cols, figsize=(cols * 3.2, n * 3.0))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, it in enumerate(items):
        img_np = it["img"]
        rec_np = it["rec"]
        diff01 = it["diff"]
        ov = it["overlay"]
        gt = it["gt"]
        base = it["base"]
        score_mean = float(np.mean(diff01))
        score_max = float(np.max(diff01))

        axes[r, 0].imshow(img_np)
        axes[r, 0].set_title(f"Input\n{base}")

        axes[r, 1].imshow(rec_np)
        axes[r, 1].set_title("Reconstruction")

        axes[r, 2].imshow(diff01, cmap="jet")
        axes[r, 2].set_title(f"Anomaly map\nmean={score_mean:.3f} max={score_max:.3f}")

        axes[r, 3].imshow(ov)
        axes[r, 3].set_title("Overlay")

        axes[r, 4].imshow(gt, cmap="gray")
        axes[r, 4].set_title(f"GT mask ({defect_type})")

        for c in range(cols):
            axes[r, c].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


def save_individual_panels(out_dir: str, defect_type: str, items: List[Dict[str, object]]) -> None:
    if not items:
        return

    for i, it in enumerate(items):
        img_np = it["img"]
        rec_np = it["rec"]
        diff01 = it["diff"]
        ov = it["overlay"]
        gt = it["gt"]
        base = it["base"]

        fig, axes = plt.subplots(1, 5, figsize=(18, 4))
        axes[0].imshow(img_np)
        axes[0].set_title(f"Input ({defect_type})\n{base}")
        axes[1].imshow(rec_np)
        axes[1].set_title("Reconstruction")
        axes[2].imshow(diff01, cmap="jet")
        axes[2].set_title("Anomaly map")
        axes[3].imshow(ov)
        axes[3].set_title("Overlay")
        axes[4].imshow(gt, cmap="gray")
        axes[4].set_title("GT mask")

        for ax in axes:
            ax.axis("off")

        plt.tight_layout()
        out_path = os.path.join(out_dir, f"{defect_type}_{i:02d}_{base}")
        plt.savefig(out_path, dpi=300)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--category", type=str, default="hazelnut")
    parser.add_argument("--defects", type=str, default="crack,hole", help="Comma-separated defect types")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--num_per_defect", type=int, default=10)
    parser.add_argument("--select", type=str, default="first", choices=["first", "random"])
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--exp_dir", type=str, default=os.path.join("results", "exp_hazelnut_20260104_011311"))
    parser.add_argument("--method", type=str, default="d3r_fft")
    parser.add_argument("--model_ckpt", type=str, default="", help="Override checkpoint path")

    parser.add_argument("--out_dir", type=str, default="", help="Output directory")
    parser.add_argument("--no_individual", action="store_true")

    args = parser.parse_args()

    defect_types = [d.strip() for d in args.defects.split(",") if d.strip()]
    if not defect_types:
        raise SystemExit("No defect types provided")

    ckpt = args.model_ckpt.strip() or os.path.join(args.exp_dir, args.method, "model.pth")
    if not os.path.exists(ckpt):
        raise SystemExit(f"Checkpoint not found: {ckpt}")

    out_dir = args.out_dir.strip() or os.path.join(args.exp_dir, f"defect_eval_{'_'.join(defect_types)}")
    ensure_dir(out_dir)

    device = get_device()
    print(f"Device: {device}")
    print(f"Using checkpoint: {ckpt}")

    # Load model
    model = ConvAutoencoder()
    # weights_only=True avoids pickle execution and will be the default in future PyTorch.
    try:
        sd = torch.load(ckpt, map_location=device, weights_only=True)
    except TypeError:
        # Older torch versions don't support weights_only
        sd = torch.load(ckpt, map_location=device)
    model.load_state_dict(sd)
    model = model.to(device)
    model.eval()

    # CSV for scores
    csv_path = os.path.join(out_dir, "scores.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["defect_type", "image", "score_mean", "score_max"]) 
        writer.writeheader()

        for defect in defect_types:
            test_glob = os.path.join(args.data_root, args.category, "test", defect, "*.png")
            paths = glob(test_glob)
            if not paths:
                print(f"WARNING: no images found for defect='{defect}' using: {test_glob}")
                continue

            sel = _select_paths(paths, n=args.num_per_defect, mode=args.select, seed=args.seed)

            items: List[Dict[str, object]] = []
            defect_out_dir = os.path.join(out_dir, defect)
            ensure_dir(defect_out_dir)

            for p in sel:
                img_t = _load_image_rgb_tensor(p, args.img_size).unsqueeze(0)
                img_np, rec_np, diff01, ov = _infer(model, img_t, device)

                mpath = _mask_path(args.data_root, args.category, defect, p)
                gt = _load_mask_tensor(mpath, args.img_size) if os.path.exists(mpath) else np.zeros((args.img_size, args.img_size), dtype=np.float32)

                base = os.path.basename(p)
                score_mean = float(np.mean(diff01))
                score_max = float(np.max(diff01))

                writer.writerow({"defect_type": defect, "image": base, "score_mean": score_mean, "score_max": score_max})

                items.append({
                    "img": img_np,
                    "rec": rec_np,
                    "diff": diff01,
                    "overlay": ov,
                    "gt": gt,
                    "base": base,
                })

            # Save per-defect grid
            grid_path = os.path.join(out_dir, f"grid_{defect}.png")
            save_grid(grid_path, defect_type=defect, items=items)
            print(f"Saved grid: {grid_path}")

            if not args.no_individual:
                save_individual_panels(defect_out_dir, defect_type=defect, items=items)
                print(f"Saved individual panels to: {defect_out_dir}")

    print(f"Scores saved to: {csv_path}")
    print(f"All outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
