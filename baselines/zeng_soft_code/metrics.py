"""Evaluation metrics: Accuracy / macro Pre / Rec / F1 / QWK."""
from __future__ import annotations

from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(y_true, y_pred):
    return {
        "acc": accuracy_score(y_true, y_pred),
        "pre": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "rec": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "qwk": cohen_kappa_score(y_true, y_pred, weights="quadratic"),
    }


def format_metrics(m):
    return (f"Acc={m['acc']*100:.2f}  Pre={m['pre']*100:.2f}  "
            f"Rec={m['rec']*100:.2f}  F1={m['f1']*100:.2f}  QWK={m['qwk']*100:.2f}")
