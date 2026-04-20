"""Evaluation metrics: Accuracy, macro Precision / Recall / F1, QWK."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    y_true_a = np.asarray(y_true)
    y_pred_a = np.asarray(y_pred)
    return {
        "acc": float(accuracy_score(y_true_a, y_pred_a)),
        "pre": float(precision_score(y_true_a, y_pred_a, average="macro", zero_division=0)),
        "rec": float(recall_score(y_true_a, y_pred_a, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true_a, y_pred_a, average="macro", zero_division=0)),
        "qwk": float(cohen_kappa_score(y_true_a, y_pred_a, weights="quadratic")),
    }


def format_metrics(m: Dict[str, float]) -> str:
    return (
        f"Acc={m['acc']*100:.2f}  Pre={m['pre']*100:.2f}  "
        f"Rec={m['rec']*100:.2f}  F1={m['f1']*100:.2f}  "
        f"QWK={m['qwk']*100:.2f}"
    )
