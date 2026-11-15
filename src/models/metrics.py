"""Comprehensive evaluation metrics for multi-class flood susceptibility models."""

from typing import Dict, Any, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)
from sklearn.preprocessing import label_binarize


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    n_classes: int = 4,
) -> Dict[str, Any]:
    """
    Compute full suite of classification metrics:
    Accuracy, Macro/Weighted Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix.
    """
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    prec_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    rec_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))

    metrics: Dict[str, Any] = {
        "accuracy": float(acc),
        "precision_macro": float(prec_macro),
        "precision_weighted": float(prec_weighted),
        "recall_macro": float(rec_macro),
        "recall_weighted": float(rec_weighted),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": cm.tolist(),
    }

    # If predicted probabilities are available, compute ROC-AUC and PR-AUC
    if y_prob is not None:
        try:
            y_bin = label_binarize(y_true, classes=list(range(n_classes)))
            # Handle edge case where not all classes appear in test fold
            if y_bin.shape[1] == 1:
                y_bin = np.hstack([1 - y_bin, y_bin])

            roc_auc_macro = roc_auc_score(y_bin, y_prob, average="macro", multi_class="ovr")
            roc_auc_weighted = roc_auc_score(y_bin, y_prob, average="weighted", multi_class="ovr")
            pr_auc_macro = average_precision_score(y_bin, y_prob, average="macro")
            pr_auc_weighted = average_precision_score(y_bin, y_prob, average="weighted")

            metrics["roc_auc_macro"] = float(roc_auc_macro)
            metrics["roc_auc_weighted"] = float(roc_auc_weighted)
            metrics["pr_auc_macro"] = float(pr_auc_macro)
            metrics["pr_auc_weighted"] = float(pr_auc_weighted)
        except Exception as e:
            metrics["roc_auc_macro"] = None
            metrics["roc_auc_weighted"] = None
            metrics["pr_auc_macro"] = None
            metrics["pr_auc_weighted"] = None
            metrics["auc_calc_warning"] = str(e)

    return metrics
