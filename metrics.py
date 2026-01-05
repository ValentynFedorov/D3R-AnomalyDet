from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import cv2
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


@dataclass
class Curve:
    auc_roc: float
    ap: float
    fpr: np.ndarray
    tpr: np.ndarray
    precision: np.ndarray
    recall: np.ndarray


def _safe_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    # roc_auc_score fails if only one class exists
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def compute_curves(labels: np.ndarray, scores: np.ndarray) -> Curve:
    labels = labels.astype(np.int32)
    scores = scores.astype(np.float32)

    auc_roc = _safe_auc(labels, scores)
    ap = float(average_precision_score(labels, scores)) if len(np.unique(labels)) > 1 else float("nan")

    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)

    return Curve(
        auc_roc=auc_roc,
        ap=ap,
        fpr=fpr.astype(np.float32),
        tpr=tpr.astype(np.float32),
        precision=precision.astype(np.float32),
        recall=recall.astype(np.float32),
    )


def image_level_metrics(image_scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    c = compute_curves(labels, image_scores)
    return {"image_roc_auc": c.auc_roc, "image_ap": c.ap}


def pixel_level_metrics(pixel_maps: np.ndarray, masks: np.ndarray) -> Dict[str, float]:
    """Compute pixel ROC-AUC and pixel AP over the whole test set.

    pixel_maps: (N,H,W) float
    masks:      (N,H,W) binary {0,1}
    """
    scores = pixel_maps.reshape(-1).astype(np.float32)
    labels = masks.reshape(-1).astype(np.int32)
    c = compute_curves(labels, scores)
    return {"pixel_roc_auc": c.auc_roc, "pixel_ap": c.ap}


def pro_auc(
    pixel_maps: np.ndarray,
    masks: np.ndarray,
    max_fpr: float = 0.3,
    num_thresholds: int = 200,
) -> Dict[str, np.ndarray | float]:
    """Compute PRO-AUC (Per-Region Overlap) as used in MVTec AD.

    This is a simplified, paper-friendly implementation:
    - Normalize anomaly maps globally to [0,1]
    - Sweep thresholds
    - Compute PRO as average overlap over all GT connected components
    - Compute FPR as FP pixels / all negative pixels
    - Integrate PRO vs FPR for FPR <= max_fpr, and normalize by max_fpr
    """

    pixel_maps = pixel_maps.astype(np.float32)
    masks = masks.astype(np.uint8)

    # Global min-max normalization
    mn = float(pixel_maps.min())
    mx = float(pixel_maps.max())
    maps = (pixel_maps - mn) / (mx - mn + 1e-8)

    thresholds = np.linspace(0.0, 1.0, num_thresholds, dtype=np.float32)

    # Precompute connected components for all GT masks
    cc_labels = []
    cc_areas = []
    for m in masks:
        if m.max() == 0:
            cc_labels.append(None)
            cc_areas.append([])
            continue
        num, lbl = cv2.connectedComponents(m)
        areas = [int((lbl == i).sum()) for i in range(1, num)]
        cc_labels.append(lbl)
        cc_areas.append(areas)

    neg_total = float((masks == 0).sum())

    fprs = []
    pros = []
    for t in thresholds:
        pred = (maps >= t).astype(np.uint8)

        # FPR over all negative pixels
        fp = float(pred[masks == 0].sum())
        fpr = fp / (neg_total + 1e-8)

        # PRO over GT regions
        overlaps = []
        for i, lbl in enumerate(cc_labels):
            if lbl is None:
                continue
            pred_i = pred[i]
            for region_id, area in enumerate(cc_areas[i], start=1):
                if area <= 0:
                    continue
                region = (lbl == region_id)
                inter = float(pred_i[region].sum())
                overlaps.append(inter / area)

        pro = float(np.mean(overlaps)) if overlaps else 0.0

        fprs.append(fpr)
        pros.append(pro)

    fprs = np.asarray(fprs, dtype=np.float32)
    pros = np.asarray(pros, dtype=np.float32)

    order = np.argsort(fprs)
    fprs = fprs[order]
    pros = pros[order]

    keep = fprs <= max_fpr
    fprs_k = fprs[keep]
    pros_k = pros[keep]

    if fprs_k.size < 2:
        return {"pro_auc": 0.0, "fpr": fprs_k, "pro": pros_k}

    auc = float(np.trapz(pros_k, fprs_k) / max_fpr)
    return {"pro_auc": auc, "fpr": fprs_k, "pro": pros_k}
