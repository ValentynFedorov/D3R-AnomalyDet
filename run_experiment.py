from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from ad_data import MVTecDatasetWithGT
from gradient_loss import compute_gradient_magnitude
from metrics import compute_curves, image_level_metrics, pixel_level_metrics, pro_auc
from methods.ae import (
    AEConfig,
    AEGradientConfig,
    AEGradientPerceptualConfig,
    AEPerceptualConfig,
    AutoencoderGradient,
    AutoencoderGradientPerceptual,
    AutoencoderMSE,
    AutoencoderPerceptual,
)
from methods.d3r import D3RConfig, make_d3r_fft, make_d3r_fft_ssim, make_d3r_mse
from methods.padim import PaDiM, PaDiMConfig
from methods.patchcore import PatchCoreConfig, PatchCoreLite
from methods.stfpm import STFPM, STFPMConfig
from utils import ensure_dir, get_device, minmax_norm, overlay_heatmap, set_seed, to_numpy_hwc01

# PLAN: Use 5 diverse categories to show robustness
CATEGORIES_TO_RUN = ["bottle","cable","capsule","leather","pill","tile","toothbrush","transistor","wood", "zipper","hazelnut", "metal_nut", "screw", "carpet", "grid"]


def _save_json(path: str, obj: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _plot_curve(
        curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
        title: str,
        xlabel: str,
        ylabel: str,
        out_path_png: str,
) -> None:
    plt.figure(figsize=(6, 6))
    for name, (x, y) in curves.items():
        plt.plot(x, y, linewidth=2.0, label=name)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path_png, dpi=300)
    plt.close()


def _log_spectrum(img_bchw: torch.Tensor) -> np.ndarray:
    fft = torch.fft.rfft2(img_bchw, norm="ortho")
    mag = torch.abs(fft).mean(dim=1)[0]
    mag = torch.log1p(mag)
    return mag.detach().cpu().numpy().astype(np.float32)


def _save_qualitative(
        out_dir: str,
        method_name: str,
        imgs: torch.Tensor,
        maps: np.ndarray,
        masks: np.ndarray,
        labels: np.ndarray,
        paths: List[str],
        recon: torch.Tensor | None = None,
        show_gradient: bool = False,
        show_spectrum: bool = False,
) -> None:
    ensure_dir(out_dir)

    for i in range(imgs.size(0)):
        img_np = to_numpy_hwc01(imgs[i])
        map01 = minmax_norm(maps[i])
        overlay = overlay_heatmap(img_np, map01, alpha=0.4)
        gt = masks[i].astype(np.float32)

        if recon is not None and show_spectrum:
            rec_np = to_numpy_hwc01(recon[i])
            spec_inp = minmax_norm(_log_spectrum(imgs[i: i + 1]))
            spec_rec = minmax_norm(_log_spectrum(recon[i: i + 1]))
            spec_diff = minmax_norm(np.abs(spec_inp - spec_rec))

            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            axes[0, 0].imshow(img_np)
            axes[0, 0].set_title(f"In: {os.path.basename(paths[i])}")
            axes[0, 1].imshow(rec_np)
            axes[0, 1].set_title("Recon")
            axes[0, 2].imshow(map01, cmap="jet")
            axes[0, 2].set_title("Map")
            axes[0, 3].imshow(gt, cmap="gray")
            axes[0, 3].set_title("GT")
            axes[1, 0].imshow(spec_inp, cmap="magma")
            axes[1, 0].set_title("Spec In")
            axes[1, 1].imshow(spec_rec, cmap="magma")
            axes[1, 1].set_title("Spec Rec")
            axes[1, 2].imshow(spec_diff, cmap="inferno")
            axes[1, 2].set_title("Spec Diff")
            axes[1, 3].imshow(overlay)
            axes[1, 3].set_title("Overlay")
            for ax in axes.ravel(): ax.axis("off")

        elif recon is not None:
            rec_np = to_numpy_hwc01(recon[i])
            fig, axes = plt.subplots(1, 5, figsize=(18, 4))
            axes[0].imshow(img_np)
            axes[0].set_title("Input")
            axes[1].imshow(rec_np)
            axes[1].set_title("Recon")
            axes[2].imshow(map01, cmap="jet")
            axes[2].set_title("Map")
            axes[3].imshow(overlay)
            axes[3].set_title("Overlay")
            axes[4].imshow(gt, cmap="gray")
            axes[4].set_title("GT")
            for ax in axes: ax.axis("off")
        else:
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].imshow(img_np)
            axes[0].set_title("Input")
            axes[1].imshow(map01, cmap="jet")
            axes[1].set_title("Map")
            axes[2].imshow(overlay)
            axes[2].set_title("Overlay")
            axes[3].imshow(gt, cmap="gray")
            axes[3].set_title("GT")
            for ax in axes: ax.axis("off")

        base = os.path.basename(paths[i])
        out_path = os.path.join(out_dir, f"{method_name}_{i:02d}_{base}")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--category", type=str, default=None, help="If set, overrides the default multi-class list")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    # Epochs
    parser.add_argument("--ae_epochs", type=int, default=50)
    parser.add_argument("--d3r_epochs", type=int, default=50)
    parser.add_argument("--stfpm_epochs", type=int, default=30)

    # D3R specific
    parser.add_argument("--d3r_fft_weight", type=float, default=0.2)
    parser.add_argument("--d3r_corrupt_p", type=float, default=0.5)
    parser.add_argument("--include_d3r_ssim", action="store_true")
    parser.add_argument("--d3r_ssim_weight", type=float, default=0.5)

    # Method switches
    parser.add_argument("--no_patchcore", action="store_true")
    parser.add_argument("--ablation_only", action="store_true")
    parser.add_argument("--include_ae_grad", action="store_true")
    parser.add_argument("--skip_ae", action="store_true")

    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    # Determine which categories to run
    if args.category is not None:
        if args.category.lower() == "all":
            # Just an example list if user wants everything
            categories = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill",
                          "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
        else:
            categories = [c.strip() for c in args.category.split(",")]
    else:
        categories = CATEGORIES_TO_RUN

    print(f"Running experiments on categories: {categories}")

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = ensure_dir(os.path.join("results", f"benchmark_{run_name}"))

    all_metrics_rows: List[Dict] = []

    # We will accumulate aggregated stats here
    agg_metrics: Dict[str, Dict[str, List[float]]] = {}  # method -> {metric -> list of values}

    for cat in categories:
        print(f"\n========================================")
        print(f" PROCESSING CATEGORY: {cat}")
        print(f"========================================")

        cat_out_dir = ensure_dir(os.path.join(out_root, cat))

        # Load Data
        try:
            train_ds = MVTecDatasetWithGT(args.data_root, category=cat, phase="train", img_size=args.img_size)
            test_ds = MVTecDatasetWithGT(args.data_root, category=cat, phase="test", img_size=args.img_size)
        except Exception as e:
            print(f"Skipping {cat} due to data error: {e}")
            continue

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

        # Instantiate methods fresh for each category
        methods = []
        if not args.skip_ae:
            methods.append(AutoencoderMSE(AEConfig(img_size=args.img_size, epochs=args.ae_epochs, lr=1e-3)))
            # Add other AE variants if needed...

        d3r_cfg = D3RConfig(img_size=args.img_size, epochs=args.d3r_epochs, lr=1e-3, p_corrupt=args.d3r_corrupt_p)
        methods.append(make_d3r_mse(d3r_cfg))
        methods.append(make_d3r_fft(d3r_cfg, fft_weight=args.d3r_fft_weight))
        if args.include_d3r_ssim:
            methods.append(make_d3r_fft_ssim(d3r_cfg, fft_weight=args.d3r_fft_weight, ssim_weight=args.d3r_ssim_weight))

        if not args.ablation_only:
            methods.append(PaDiM(PaDiMConfig(img_size=args.img_size, embed_dim=100)))
            methods.append(STFPM(STFPMConfig(img_size=args.img_size, epochs=args.stfpm_epochs, lr=1e-4)))
            if not args.no_patchcore:
                methods.append(PatchCoreLite(PatchCoreConfig(img_size=args.img_size)))

        # Run per method
        cat_roc_curves = {}

        for method in methods:
            print(f"\n--- {method.name} ({cat}) ---")
            m_dir = ensure_dir(os.path.join(cat_out_dir, method.name))

            # 1. Train / Fit
            method.fit(train_loader, device, m_dir)

            # 2. Benchmark Inference Speed
            # We measure time for the whole test set prediction
            start_time = time.time()
            out = method.predict(test_loader, device)
            end_time = time.time()

            total_time = end_time - start_time
            num_images = len(test_ds)
            fps = num_images / total_time if total_time > 0 else 0.0
            print(f"[{method.name}] Inference: {num_images} images in {total_time:.2f}s => {fps:.2f} FPS")

            # 3. Calculate Metrics
            pixel_maps = out["pixel_maps"]
            image_scores = out["image_scores"]
            labels = out["labels"]
            masks = out["masks"]
            paths = out["paths"]

            im = image_level_metrics(image_scores, labels)
            pm = pixel_level_metrics(pixel_maps, masks)
            pro = pro_auc(pixel_maps, masks, max_fpr=0.3)

            row = {
                "category": cat,
                "method": method.name,
                "img_auc": im["image_roc_auc"],
                "img_ap": im["image_ap"],
                "px_auc": pm["pixel_roc_auc"],
                "px_ap": pm["pixel_ap"],
                "pro_auc": pro["pro_auc"],
                "fps": fps
            }
            all_metrics_rows.append(row)
            print(f"Results: {row}")

            # Collect for aggregation
            if method.name not in agg_metrics:
                agg_metrics[method.name] = {k: [] for k in row if k not in ["category", "method"]}
            for k, v in row.items():
                if k not in ["category", "method"]:
                    agg_metrics[method.name][k].append(v)

            # Save per-category curves for visualization
            curve = compute_curves(labels, image_scores)
            cat_roc_curves[f"{method.name}"] = (curve.fpr, curve.tpr)

            # Qualitative (Save 3 worst and 3 best)
            # Simple logic: just first few defects
            idx_def = np.where(labels == 1)[0][:3]
            if len(idx_def) > 0:
                _save_qualitative(
                    ensure_dir(os.path.join(cat_out_dir, "qualitative", method.name)),
                    method.name,
                    torch.stack([test_ds[i][0] for i in idx_def]),
                    pixel_maps[idx_def],
                    masks[idx_def],
                    labels[idx_def],
                    [paths[i] for i in idx_def],
                    recon=method.reconstruct(torch.stack([test_ds[i][0] for i in idx_def]), device) if hasattr(method,
                                                                                                               "reconstruct") else None,
                    show_spectrum=method.name.startswith("d3r")
                )

        # Plot comparison for this category
        _plot_curve(cat_roc_curves, f"ROC - {cat}", "FPR", "TPR", os.path.join(cat_out_dir, f"roc_{cat}.png"))

    print(" FINAL AGGREGATED RESULTS")

    agg_rows = []
    for m_name, metrics in agg_metrics.items():
        avg_row = {"method": m_name}
        for k, v_list in metrics.items():
            avg_row[k] = float(np.mean(v_list))
        agg_rows.append(avg_row)
        print(f"{m_name}: ImgAUC={avg_row['img_auc']:.3f}, PRO={avg_row['pro_auc']:.3f}, FPS={avg_row['fps']:.1f}")

    # Save to CSV
    keys = agg_rows[0].keys()
    with open(os.path.join(out_root, "final_average_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(agg_rows)

    # Save all raw runs
    with open(os.path.join(out_root, "all_runs_raw.csv"), "w", newline="") as f:
        if all_metrics_rows:
            w = csv.DictWriter(f, fieldnames=all_metrics_rows[0].keys())
            w.writeheader()
            w.writerows(all_metrics_rows)

    print(f"\nAll experiments finished. Results saved to: {out_root}")


if __name__ == "__main__":
    main()