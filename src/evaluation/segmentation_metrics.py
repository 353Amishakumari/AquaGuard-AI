"""Segmentation evaluation metrics: IoU, Dice Score, Precision, Recall, and Confusion Matrix."""

from typing import Dict, Any, Union
import numpy as np


def compute_segmentation_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-7
) -> Dict[str, Any]:
    """
    Compute pixel-level binary segmentation metrics for flood inundation masks:
    IoU (Jaccard Index), Dice Score (F1), Precision, Recall, and Confusion Matrix.
    Handles class imbalance and empty masks gracefully.
    """
    y_true_bin = (y_true > 0).astype(np.uint8).flatten()
    y_pred_bin = (y_pred > 0).astype(np.uint8).flatten()

    if y_true_bin.shape != y_pred_bin.shape:
        raise ValueError(
            f"Shape mismatch: ground truth {y_true_bin.shape} vs prediction {y_pred_bin.shape}"
        )

    tp = int(np.sum((y_true_bin == 1) & (y_pred_bin == 1)))
    fp = int(np.sum((y_true_bin == 0) & (y_pred_bin == 1)))
    fn = int(np.sum((y_true_bin == 1) & (y_pred_bin == 0)))
    tn = int(np.sum((y_true_bin == 0) & (y_pred_bin == 0)))

    # Intersection over Union (IoU)
    intersection = tp
    union = tp + fp + fn
    iou = float((intersection + eps) / (union + eps)) if union > 0 else (1.0 if tp == 0 and fp == 0 and fn == 0 else 0.0)

    # Dice Coefficient / F1
    dice = float((2.0 * intersection + eps) / (2.0 * intersection + fp + fn + eps))

    # Precision & Recall
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if tp == 0 and fp == 0 else 0.0)
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if tp == 0 and fn == 0 else 0.0)
    accuracy = float((tp + tn) / (tp + tn + fp + fn)) if (tp + tn + fp + fn) > 0 else 0.0

    return {
        "iou": round(iou, 4),
        "dice_score": round(dice, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "accuracy": round(accuracy, 4),
        "confusion_matrix": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
        },
        "target_flood_pixels": int(np.sum(y_true_bin)),
        "predicted_flood_pixels": int(np.sum(y_pred_bin)),
    }
