import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    precision_recall_fscore_support,
)


def compute_metrics(y_true, y_pred, num_labels):
    if not len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("Expected one prediction per labeled passage.")
    levels = np.arange(num_labels)
    if not np.isin(y_true, levels).all() or not np.isin(y_pred, levels).all():
        raise ValueError("Class index outside the ordered label range.")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=levels, average="weighted", zero_division=0
    )
    qwk = None
    if len(set(y_true) | set(y_pred)) > 1:
        qwk = float(cohen_kappa_score(y_true, y_pred, labels=levels, weights="quadratic"))
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "pre": float(precision),
        "rec": float(recall),
        "f1": float(f1),
        "qwk": qwk,
    }


def format_metrics(m):
    return "  ".join(
        f"{key.upper()}={m[key] * 100:.2f}" if m[key] is not None else f"{key.upper()}=NA"
        for key in ("acc", "pre", "rec", "f1", "qwk")
    )
