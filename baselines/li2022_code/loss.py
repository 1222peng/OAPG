"""Length-Balanced Loss (Li et al. 2022, \u00a73.3).

Motivation: readability corpora strongly correlate text *length* with
class, so a vanilla CE loss lets long-text classes dominate the gradient
and ends up encoding length as a shortcut.  The paper re-weights each
training sample by the inverse joint frequency of its (length-bin,
class) cell, so that every (bin, class) cell contributes equally on
average.

Implementation
--------------
1. Bin the training-text lengths into ``num_bins`` equal-frequency
   quantile bins (default 4 \u2192 quartiles).
2. For each (bin b, class c) cell, count the number of training
   samples ``N_{b,c}``.
3. Per-sample weight:  w_i = 1 / N_{b(i), c(i)},
   then rescale so that the mean weight on the training set equals 1.
4. At training time, the per-sample cross-entropy is multiplied by w_i
   before averaging.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _quantile_edges(lengths: List[int], num_bins: int) -> List[float]:
    """Interior right-edges of ``num_bins`` equal-frequency bins."""
    if num_bins <= 1:
        return []
    qs = np.linspace(0.0, 100.0, num_bins + 1)[1:-1]
    return np.percentile(np.asarray(lengths, dtype=np.float64), qs).tolist()


def _assign_bin(length: int, edges: List[float]) -> int:
    for i, e in enumerate(edges):
        if length <= e:
            return i
    return len(edges)


def compute_length_balanced_weights(
    lengths: List[int],
    labels,
    num_labels: int,
    num_bins: int = 4,
) -> Tuple[np.ndarray, List[float]]:
    """Return (per-sample weights length N_train, bin-edges)."""
    edges = _quantile_edges(lengths, num_bins)
    bins = np.asarray([_assign_bin(L, edges) for L in lengths], dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)

    counts = np.zeros((num_bins, num_labels), dtype=np.float64)
    for b, y in zip(bins, labels):
        counts[b, y] += 1.0

    w = np.zeros(len(labels), dtype=np.float32)
    for i, (b, y) in enumerate(zip(bins, labels)):
        c = counts[b, y]
        w[i] = (1.0 / c) if c > 0 else 0.0

    # Normalise so that mean weight == 1 on training set
    mean_w = w[w > 0].mean() if np.any(w > 0) else 1.0
    w = w / max(float(mean_w), 1e-8)
    return w, edges


class LengthBalancedCE:
    """Cross-entropy weighted by a precomputed per-training-sample weight."""

    def __init__(self, weights_per_sample: np.ndarray):
        self.w = torch.as_tensor(weights_per_sample, dtype=torch.float32)

    def to(self, device: torch.device) -> "LengthBalancedCE":
        self.w = self.w.to(device)
        return self

    def __call__(self, logits: torch.Tensor,
                 labels: torch.Tensor,
                 indices: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, labels, reduction="none")
        sample_w = self.w[indices]
        return (ce * sample_w).mean()
