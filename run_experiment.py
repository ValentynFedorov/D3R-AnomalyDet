from __future__ import annotations

import argparse
import csv
import json
import os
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


def _save_json(path: str, obj: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def _plot_curve(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
    title: str,
    xlabel: str,
    ylabel: str,
    out_path_png: str,
    out_path_pdf: str | None = None,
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
    if out_path_pdf is not None:
        plt.savefig(out_path_pdf)
    plt.close()


def _plot_score_hist(
    scores_by_method: Dict[str, np.ndarray],
    labels: np.ndarray,
    out_path_png: str,
    out_path_pdf: str | None = None,
) -> None:
    plt.figure(figsize=(7, 4))
    for name, scores in scores_by_method.items():
        plt.hist(scores[labels == 0], bins=40, alpha=0.30, density=True, label=f"{name} (good)")
        plt.hist(scores[labels == 1], bins=40, alpha=0.30, density=True, label=f"{name} (defect)")
    plt.xlabel("Image anomaly score")
    plt.ylabel("Density")
    plt.title("Score distributions")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path_png, dpi=300)
    if out_path_pdf is not None:
        plt.savefig(out_path_pdf)
    plt.close()


def _select_examples(scores: np.ndarray, labels: np.ndarray, n_defect: int = 4, n_hard_good: int = 2) -> List[int]:
    idx_def = np.where(labels == 1)[0]
    idx_good = np.where(labels == 0)[0]

    # Top anomalies among defective samples
    def_sorted = idx_def[np.argsort(scores[idx_def])[::-1]] if idx_def.size else np.array([], dtype=int)

    # Hard negatives: highest scores among good samples
    good_sorted = idx_good[np.argsort(scores[idx_good])[::-1]] if idx_good.size else np.array([], dtype=int)

    picks = []
    picks.extend(def_sorted[:n_defect].tolist())
    picks.extend(good_sorted[:n_hard_good].tolist())

    # Unique, keep order
    seen = set()
    out = []
    for i in picks:
        if i not in seen:
            out.append(int(i))
            seen.add(int(i))
    return out


def _log_spectrum(img_bchw: torch.Tensor) -> np.ndarray:
    """Compute log-magnitude spectrum for visualization.

    Args:
        img_bchw: (1,C,H,W) float tensor
    Returns:
        (H, W//2+1) numpy array
    """
    fft = torch.fft.rfft2(img_bchw, norm="ortho")
    mag = torch.abs(fft).mean(dim=1)[0]  # (H, W//2+1)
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

            spec_inp = minmax_norm(_log_spectrum(imgs[i : i + 1]))
            spec_rec = minmax_norm(_log_spectrum(recon[i : i + 1]))
            spec_diff = minmax_norm(np.abs(spec_inp - spec_rec))

            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            axes[0, 0].imshow(img_np)
            axes[0, 0].set_title(f"Input ({'DEFECT' if labels[i] == 1 else 'GOOD'})")
            axes[0, 1].imshow(rec_np)
            axes[0, 1].set_title("Reconstruction")
            axes[0, 2].imshow(map01, cmap="jet")
            axes[0, 2].set_title("Anomaly map")
            axes[0, 3].imshow(gt, cmap="gray")
            axes[0, 3].set_title("GT mask")

            axes[1, 0].imshow(spec_inp, cmap="magma")
            axes[1, 0].set_title("Input Spectrum")
            axes[1, 1].imshow(spec_rec, cmap="magma")
            axes[1, 1].set_title("Recon Spectrum")
            axes[1, 2].imshow(spec_diff, cmap="inferno")
            axes[1, 2].set_title("Spectrum Diff")
            axes[1, 3].imshow(overlay)
            axes[1, 3].set_title("Overlay")

            for ax in axes.ravel():
                ax.axis("off")

        elif recon is not None and show_gradient:
            rec_np = to_numpy_hwc01(recon[i])
            grad_inp = compute_gradient_magnitude(imgs[i : i + 1]).cpu().numpy()[0]
            grad_rec = compute_gradient_magnitude(recon[i : i + 1]).cpu().numpy()[0]
            grad_inp_n = minmax_norm(grad_inp)
            grad_rec_n = minmax_norm(grad_rec)

            fig, axes = plt.subplots(2, 4, figsize=(16, 8))
            axes[0, 0].imshow(img_np)
            axes[0, 0].set_title(f"Input ({'DEFECT' if labels[i] == 1 else 'GOOD'})")
            axes[0, 1].imshow(rec_np)
            axes[0, 1].set_title("Reconstruction")
            axes[0, 2].imshow(map01, cmap="jet")
            axes[0, 2].set_title("Anomaly map")
            axes[0, 3].imshow(gt, cmap="gray")
            axes[0, 3].set_title("GT mask")

            axes[1, 0].imshow(grad_inp_n, cmap="gray")
            axes[1, 0].set_title("Input Gradient")
            axes[1, 1].imshow(grad_rec_n, cmap="gray")
            axes[1, 1].set_title("Recon Gradient")
            axes[1, 2].imshow(np.abs(grad_inp_n - grad_rec_n), cmap="jet")
            axes[1, 2].set_title("Gradient Diff")
            axes[1, 3].imshow(overlay)
            axes[1, 3].set_title("Overlay")

            for ax in axes.ravel():
                ax.axis("off")

        elif recon is not None:
            rec_np = to_numpy_hwc01(recon[i])
            fig, axes = plt.subplots(1, 5, figsize=(18, 4))
            axes[0].imshow(img_np)
            axes[0].set_title(f"Input ({'DEFECT' if labels[i] == 1 else 'GOOD'})")
            axes[1].imshow(rec_np)
            axes[1].set_title("Reconstruction")
            axes[2].imshow(map01, cmap="jet")
            axes[2].set_title("Anomaly map")
            axes[3].imshow(overlay)
            axes[3].set_title("Overlay")
            axes[4].imshow(gt, cmap="gray")
            axes[4].set_title("GT mask")

            for ax in axes:
                ax.axis("off")
        else:
            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].imshow(img_np)
            axes[0].set_title(f"Input ({'DEFECT' if labels[i] == 1 else 'GOOD'})")
            axes[1].imshow(map01, cmap="jet")
            axes[1].set_title("Anomaly map")
            axes[2].imshow(overlay)
            axes[2].set_title("Overlay")
            axes[3].imshow(gt, cmap="gray")
            axes[3].set_title("GT mask")

            for ax in axes:
                ax.axis("off")

        base = os.path.basename(paths[i])
        out_path = os.path.join(out_dir, f"{method_name}_{i:02d}_{base}")
        plt.tight_layout()
        plt.savefig(out_path, dpi=300)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data")
    parser.add_argument("--category", type=str, default="hazelnut")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    # Training schedules
    parser.add_argument("--ae_epochs", type=int, default=50)
    parser.add_argument("--ae_perc_epochs", type=int, default=50)
    parser.add_argument("--ae_grad_epochs", type=int, default=50)
    parser.add_argument("--ae_grad_perc_epochs", type=int, default=50)

    parser.add_argument("--d3r_epochs", type=int, default=50)
    parser.add_argument("--d3r_fft_weight", type=float, default=0.2)
    parser.add_argument("--d3r_corrupt_p", type=float, default=0.5)

    # SSIM is optional (not used by default). Keeping it for ablations.
    parser.add_argument("--include_d3r_ssim", action="store_true")
    parser.add_argument("--d3r_ssim_weight", type=float, default=0.5)

    parser.add_argument("--stfpm_epochs", type=int, default=30)

    # Method toggles
    parser.add_argument("--no_patchcore", action="store_true")
    parser.add_argument(
        "--ablation_only", action="store_true", help="Run only AE/D3R ablation methods (skip PaDiM/STFPM/PatchCore)"
    )
    parser.add_argument(
        "--include_ae_grad",
        action="store_true",
        help="Also run AE gradient-based variants (slower; usually weaker than SSIM in D3R).",
    )
    parser.add_argument(
        "--skip_ae",
        action="store_true",
        help="Skip training AE baselines (useful if you only want D3R / feature-based baselines).",
    )

    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device()
    print(f"Device: {device}")

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = ensure_dir(os.path.join("results", f"exp_{args.category}_{run_name}"))
    plots_dir = ensure_dir(os.path.join(out_root, "plots"))
    qual_dir = ensure_dir(os.path.join(out_root, "qualitative"))

    # --- Data ---
    train_ds = MVTecDatasetWithGT(args.data_root, category=args.category, phase="train", img_size=args.img_size)
    test_ds = MVTecDatasetWithGT(args.data_root, category=args.category, phase="test", img_size=args.img_size)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # --- Methods ---
    methods = []

    # AE baselines (optional)
    if not args.skip_ae:
        methods.append(
            AutoencoderMSE(
                AEConfig(img_size=args.img_size, epochs=args.ae_epochs, lr=1e-3, score_reduction="max", amp=True)
            )
        )

        if args.include_ae_grad:
            methods.append(
                AutoencoderGradient(
                    AEGradientConfig(
                        img_size=args.img_size,
                        epochs=args.ae_grad_epochs,
                        lr=1e-3,
                        score_reduction="max",
                        amp=True,
                        lambda_grad=1.0,
                    )
                )
            )

        methods.append(
            AutoencoderPerceptual(
                AEPerceptualConfig(
                    img_size=args.img_size,
                    epochs=args.ae_perc_epochs,
                    lr=1e-3,
                    score_reduction="max",
                    amp=True,
                    lambda_perc=0.1,
                    percep_size=128,
                )
            )
        )

        if args.include_ae_grad:
            methods.append(
                AutoencoderGradientPerceptual(
                    AEGradientPerceptualConfig(
                        img_size=args.img_size,
                        epochs=args.ae_grad_perc_epochs,
                        lr=1e-3,
                        score_reduction="max",
                        amp=True,
                        lambda_perc=0.1,
                        lambda_grad=0.5,
                        percep_size=128,
                    )
                )
            )

    # D3R-Net (self-supervised denoising/inpainting + spectral loss + SSIM structure)
    d3r_cfg = D3RConfig(
        img_size=args.img_size,
        epochs=args.d3r_epochs,
        lr=1e-3,
        score_reduction="max",
        amp=True,
        p_corrupt=float(args.d3r_corrupt_p),
    )
    methods.append(make_d3r_mse(d3r_cfg))
    methods.append(make_d3r_fft(d3r_cfg, fft_weight=float(args.d3r_fft_weight)))
    if args.include_d3r_ssim:
        methods.append(
            make_d3r_fft_ssim(
                d3r_cfg, fft_weight=float(args.d3r_fft_weight), ssim_weight=float(args.d3r_ssim_weight)
            )
        )

    if not args.ablation_only:
        methods.append(
            PaDiM(PaDiMConfig(img_size=args.img_size, embed_dim=100, cov_reg=0.01, seed=args.seed, score_reduction="max"))
        )
        methods.append(
            STFPM(STFPMConfig(img_size=args.img_size, epochs=args.stfpm_epochs, lr=1e-4, score_reduction="max", amp=True))
        )

        if not args.no_patchcore:
            methods.append(
                PatchCoreLite(
                    PatchCoreConfig(img_size=args.img_size, max_memory_samples=20000, n_neighbors=1, seed=args.seed, score_reduction="max")
                )
            )

    summary_rows: List[Dict[str, float]] = []

    image_roc_curves = {}
    image_pr_curves = {}
    pixel_roc_curves = {}
    pixel_pr_curves = {}
    pro_curves = {}

    # Keep raw metrics for paper tables
    metrics_by_method: Dict[str, Dict[str, float]] = {}

    scores_for_hist = {}

    # We reuse labels/masks/paths from each method output (they should be identical)
    common_labels = None
    common_masks = None
    common_paths = None

    for method in methods:
        print(f"\n=== Running: {method.name} ===")
        mdir = ensure_dir(os.path.join(out_root, method.name))

        # Fit
        method.fit(train_loader, device, mdir)

        # Predict
        out = method.predict(test_loader, device)
        pixel_maps = out["pixel_maps"]
        image_scores = out["image_scores"]
        labels = out["labels"]
        masks = out["masks"]
        paths = out["paths"]

        if common_labels is None:
            common_labels = labels
            common_masks = masks
            common_paths = paths

        # Metrics
        im = image_level_metrics(image_scores, labels)
        pm = pixel_level_metrics(pixel_maps, masks)
        pro = pro_auc(pixel_maps, masks, max_fpr=0.3, num_thresholds=200)

        metrics = {
            **im,
            **pm,
            "pro_auc": float(pro["pro_auc"]),
        }

        print(
            f"[{method.name}] image_roc_auc={metrics['image_roc_auc']:.4f} | pixel_roc_auc={metrics['pixel_roc_auc']:.4f} | pro_auc={metrics['pro_auc']:.4f}"
        )
        metrics_by_method[method.name] = metrics

        _save_json(os.path.join(mdir, "metrics.json"), metrics)
        summary_rows.append({"method": method.name, **metrics})

        # Curves (store for combined plots)
        img_curve = compute_curves(labels, image_scores)
        image_roc_curves[f"{method.name} (AUC={metrics['image_roc_auc']:.3f})"] = (img_curve.fpr, img_curve.tpr)
        image_pr_curves[f"{method.name} (AP={metrics['image_ap']:.3f})"] = (img_curve.recall, img_curve.precision)

        px_curve = compute_curves(masks.reshape(-1), pixel_maps.reshape(-1))
        pixel_roc_curves[f"{method.name} (AUC={metrics['pixel_roc_auc']:.3f})"] = (px_curve.fpr, px_curve.tpr)
        pixel_pr_curves[f"{method.name} (AP={metrics['pixel_ap']:.3f})"] = (px_curve.recall, px_curve.precision)

        pro_curves[f"{method.name} (AUC={metrics['pro_auc']:.3f})"] = (pro["fpr"], pro["pro"])

        scores_for_hist[method.name] = image_scores

        # Qualitative examples
        picks = _select_examples(image_scores, labels, n_defect=4, n_hard_good=2)
        if len(picks) > 0:
            # Load selected images again as a small batch for clean plotting
            imgs_sel = []
            maps_sel = []
            masks_sel = []
            labels_sel = []
            paths_sel = []

            for i in picks:
                img_t, lab, m, _, p = test_ds[i]
                imgs_sel.append(img_t)
                maps_sel.append(pixel_maps[i])
                masks_sel.append(m)
                labels_sel.append(lab)
                paths_sel.append(p)

            imgs_sel_t = torch.stack(imgs_sel, dim=0)
            maps_sel_np = np.stack(maps_sel, axis=0)
            masks_sel_np = np.stack([ms.detach().cpu().numpy() if torch.is_tensor(ms) else ms for ms in masks_sel], axis=0)
            labels_sel_np = np.asarray(labels_sel)

            recon = None
            if hasattr(method, "reconstruct"):
                recon = method.reconstruct(imgs_sel_t, device)

            # Extra visualizations:
            # - AE: gradient maps
            # - D3R: frequency spectra
            show_grad = method.name.startswith("ae_")
            show_spec = method.name.startswith("d3r_")

            _save_qualitative(
                out_dir=ensure_dir(os.path.join(qual_dir, method.name)),
                method_name=method.name,
                imgs=imgs_sel_t,
                maps=maps_sel_np,
                masks=masks_sel_np,
                labels=labels_sel_np,
                paths=paths_sel,
                recon=recon,
                show_gradient=show_grad,
                show_spectrum=show_spec,
            )

    # --- Save summary CSV ---
    # --- Save summary CSV/JSON ---
    csv_path = os.path.join(out_root, "summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        for r in summary_rows:
            writer.writerow(r)

    _save_json(os.path.join(out_root, "summary.json"), {"rows": summary_rows})

    # --- Save config / environment info for reproducibility ---
    import sys

    env = {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
    }
    if torch.cuda.is_available():
        env["gpu_name"] = torch.cuda.get_device_name(0)

    _save_json(
        os.path.join(out_root, "config.json"),
        {
            "args": vars(args),
            "env": env,
            "methods": [m.name for m in methods],
        },
    )

    # --- LaTeX table snippet ---
    tex_path = os.path.join(out_root, "summary_table.tex")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("% Auto-generated table (copy into your paper)\n")
        f.write("\\begin{tabular}{lccccc}\\hline\n")
        f.write("Method & Img AUC & Img AP & Px AUC & Px AP & PRO AUC \\\\ \\hline\n")
        for r in summary_rows:
            f.write(
                f"{r['method']} & {r['image_roc_auc']:.3f} & {r['image_ap']:.3f} & {r['pixel_roc_auc']:.3f} & {r['pixel_ap']:.3f} & {r['pro_auc']:.3f} \\\\ \n"
            )
        f.write("\\hline\\end{tabular}\n")

    # --- Combined plots (PNG + PDF) ---
    _plot_curve(
        image_roc_curves,
        title=f"Image ROC - {args.category}",
        xlabel="FPR",
        ylabel="TPR",
        out_path_png=os.path.join(plots_dir, "image_roc_all.png"),
        out_path_pdf=os.path.join(plots_dir, "image_roc_all.pdf"),
    )
    _plot_curve(
        image_pr_curves,
        title=f"Image PR - {args.category}",
        xlabel="Recall",
        ylabel="Precision",
        out_path_png=os.path.join(plots_dir, "image_pr_all.png"),
        out_path_pdf=os.path.join(plots_dir, "image_pr_all.pdf"),
    )
    _plot_curve(
        pixel_roc_curves,
        title=f"Pixel ROC - {args.category}",
        xlabel="FPR",
        ylabel="TPR",
        out_path_png=os.path.join(plots_dir, "pixel_roc_all.png"),
        out_path_pdf=os.path.join(plots_dir, "pixel_roc_all.pdf"),
    )
    _plot_curve(
        pixel_pr_curves,
        title=f"Pixel PR - {args.category}",
        xlabel="Recall",
        ylabel="Precision",
        out_path_png=os.path.join(plots_dir, "pixel_pr_all.png"),
        out_path_pdf=os.path.join(plots_dir, "pixel_pr_all.pdf"),
    )
    _plot_curve(
        pro_curves,
        title=f"PRO curve (FPR<=0.3) - {args.category}",
        xlabel="FPR",
        ylabel="PRO",
        out_path_png=os.path.join(plots_dir, "pro_all.png"),
        out_path_pdf=os.path.join(plots_dir, "pro_all.pdf"),
    )

    _plot_score_hist(
        scores_for_hist,
        common_labels,
        out_path_png=os.path.join(plots_dir, "score_hist_all.png"),
        out_path_pdf=os.path.join(plots_dir, "score_hist_all.pdf"),
    )

    print(f"\nDone. Results saved to: {out_root}")


if __name__ == "__main__":
    main()
