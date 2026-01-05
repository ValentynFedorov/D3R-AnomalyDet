import os
import random
from typing import Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve
from torch.utils.data import DataLoader

from ad_model import ConvAutoencoder
from ad_data import MVTecDataset


# ---------------- CONFIG ----------------
CATEGORY = "hazelnut"  # e.g. 'hazelnut', 'screw', 'carpet', ...
DATA_ROOT = "data"  # TODO: set this to your extracted MVTec root
EPOCHS = 10
BATCH_SIZE = 16
LR = 1e-3
IMG_SIZE = 128
NUM_EXAMPLES_TO_SAVE = 12
RESULTS_DIR = "results"
SEED = 42


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train(model: ConvAutoencoder, train_loader: DataLoader, device: torch.device) -> None:
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    losses = []

    print("[Train] Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0

        for imgs, _, _ in train_loader:
            imgs = imgs.to(device)

            recon = model(imgs)
            loss = criterion(recon, imgs)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * imgs.size(0)

        epoch_loss /= len(train_loader.dataset)
        losses.append(epoch_loss)
        print(f"[Train] Epoch {epoch + 1:03d}/{EPOCHS}, Loss: {epoch_loss:.6f}")

    # Save model
    model_path = os.path.join(RESULTS_DIR, f"conv_autoencoder_{CATEGORY}.pth")
    torch.save(model.state_dict(), model_path)
    print(f"[Train] Model saved to: {model_path}")

    # Plot training loss
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, EPOCHS + 1), losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Reconstruction Loss (MSE)")
    plt.title(f"Training Loss - {CATEGORY}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    loss_plot_path = os.path.join(RESULTS_DIR, f"train_loss_{CATEGORY}.png")
    plt.savefig(loss_plot_path, dpi=200)
    plt.close()
    print(f"[Train] Loss curve saved to: {loss_plot_path}")


@torch.no_grad()
def compute_reconstruction(
    model: ConvAutoencoder, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pixel-wise difference maps and scalar anomaly scores for all test images.

    Returns:
        scores: (N,) scalar anomaly scores
        labels: (N,) 0/1 labels (0=good, 1=defect)
        paths:  (N,) image paths
    """

    model.eval()

    all_scores = []
    all_labels = []
    all_paths = []

    for imgs, labels, paths in loader:
        imgs = imgs.to(device)
        recon = model(imgs)

        # Per-pixel absolute difference, mean over channels -> (B, H, W)
        diff = torch.abs(imgs - recon).mean(dim=1)

        # Scalar anomaly score per image: mean over spatial dimensions
        scores = diff.view(diff.size(0), -1).mean(dim=1).cpu().numpy()

        all_scores.append(scores)
        all_labels.append(labels.numpy())
        all_paths.extend(paths)

    scores = np.concatenate(all_scores, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    paths = np.array(all_paths)

    return scores, labels, paths


def plot_metrics(scores: np.ndarray, labels: np.ndarray) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- ROC & AUC ---
    auc_roc = roc_auc_score(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)

    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc_roc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {CATEGORY}")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_path = os.path.join(RESULTS_DIR, f"roc_{CATEGORY}.png")
    plt.savefig(roc_path, dpi=200)
    plt.close()
    print(f"[Eval] ROC curve saved to: {roc_path}")

    # --- PR & AP ---
    ap = average_precision_score(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)

    plt.figure(figsize=(5, 5))
    plt.plot(recall, precision, label=f"AP = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve - {CATEGORY}")
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    pr_path = os.path.join(RESULTS_DIR, f"pr_{CATEGORY}.png")
    plt.savefig(pr_path, dpi=200)
    plt.close()
    print(f"[Eval] PR curve saved to: {pr_path}")

    # --- Score distribution ---
    plt.figure(figsize=(6, 4))
    plt.hist(scores[labels == 0], bins=50, alpha=0.7, label="good", density=True)
    plt.hist(scores[labels == 1], bins=50, alpha=0.7, label="defect", density=True)
    plt.xlabel("Anomaly Score (mean reconstruction error)")
    plt.ylabel("Density")
    plt.title(f"Score Distribution - {CATEGORY}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    hist_path = os.path.join(RESULTS_DIR, f"score_hist_{CATEGORY}.png")
    plt.savefig(hist_path, dpi=200)
    plt.close()
    print(f"[Eval] Score histogram saved to: {hist_path}")


@torch.no_grad()
def save_example_visualizations(
    model: ConvAutoencoder,
    loader: DataLoader,
    device: torch.device,
    num_examples: int = NUM_EXAMPLES_TO_SAVE,
) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    model.eval()

    saved = 0

    for imgs, labels, paths in loader:
        if saved >= num_examples:
            break

        imgs = imgs.to(device)
        recon = model(imgs)

        # diff: (B, H, W)
        diff = torch.abs(imgs - recon).mean(dim=1)

        for i in range(imgs.size(0)):
            if saved >= num_examples:
                break

            img = imgs[i]
            rec = recon[i]
            d = diff[i]
            label = labels[i].item()
            path = paths[i]

            # Convert to numpy for plotting
            inp_np = img.permute(1, 2, 0).cpu().numpy()
            rec_np = rec.permute(1, 2, 0).cpu().numpy()
            diff_np = d.cpu().numpy()

            # Normalize diff to [0,1]
            diff_norm = (diff_np - diff_np.min()) / (diff_np.max() - diff_np.min() + 1e-8)

            heatmap = cv2.applyColorMap(np.uint8(255 * diff_norm), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0

            overlay = 0.6 * inp_np + 0.4 * heatmap

            fig, axes = plt.subplots(1, 4, figsize=(16, 4))
            axes[0].imshow(inp_np)
            axes[0].set_title(f"Input ({'DEFECT' if label == 1 else 'GOOD'})")

            axes[1].imshow(rec_np)
            axes[1].set_title("Reconstruction")

            axes[2].imshow(diff_norm, cmap="jet")
            axes[2].set_title("Difference Map")

            axes[3].imshow(overlay)
            axes[3].set_title("Overlay")

            for ax in axes:
                ax.axis("off")

            base_name = os.path.basename(path)
            out_path = os.path.join(RESULTS_DIR, f"example_{saved:02d}_{base_name}")
            plt.tight_layout()
            plt.savefig(out_path, dpi=200)
            plt.close(fig)

            print(f"[Eval] Saved visualization: {out_path}")
            saved += 1


def main() -> None:
    set_seed(SEED)
    device = get_device()
    print(f"Using device: {device}")

    # --- Data ---
    train_ds = MVTecDataset(DATA_ROOT, category=CATEGORY, phase="train", img_size=IMG_SIZE)
    test_ds = MVTecDataset(DATA_ROOT, category=CATEGORY, phase="test", img_size=IMG_SIZE)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # --- Model ---
    model = ConvAutoencoder().to(device)

    # --- Train ---
    train(model, train_loader, device)

    # --- Evaluate ---
    print("[Eval] Computing per-image anomaly scores...")
    scores, labels, paths = compute_reconstruction(model, test_loader, device)
    print(f"[Eval] Scores shape: {scores.shape}, Labels shape: {labels.shape}")

    plot_metrics(scores, labels)

    # --- Example reconstructions & anomaly maps ---
    print("[Eval] Saving qualitative visualizations...")
    save_example_visualizations(model, test_loader, device, num_examples=NUM_EXAMPLES_TO_SAVE)

    print(f"All results saved to '{RESULTS_DIR}' directory.")


if __name__ == "__main__":
    main()
