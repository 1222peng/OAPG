from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _quantile_edges(lengths: list[int], num_bins: int) -> list[float]:

    if num_bins <= 1:
        return []
    qs = np.linspace(0.0, 100.0, num_bins + 1)[1:-1]
    return np.percentile(np.asarray(lengths, dtype=np.float64), qs).tolist()


def _assign_bin(length: int, edges: list[float]) -> int:
    for i, e in enumerate(edges):
        if length <= e:
            return i
    return len(edges)


def compute_length_balanced_weights(
    lengths: list[int],
    labels,
    num_labels: int,
    num_bins: int = 4,
) -> tuple[np.ndarray, list[float]]:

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

    mean_w = w[w > 0].mean() if np.any(w > 0) else 1.0
    w = w / max(float(mean_w), 1e-8)
    return w, edges


class LengthBalancedCE:
    def __init__(self, weights_per_sample: np.ndarray):
        self.w = torch.as_tensor(weights_per_sample, dtype=torch.float32)

    def to(self, device: torch.device) -> LengthBalancedCE:
        self.w = self.w.to(device)
        return self

    def __call__(
        self, logits: torch.Tensor, labels: torch.Tensor, indices: torch.Tensor
    ) -> torch.Tensor:
        ce = F.cross_entropy(logits, labels, reduction="none")
        sample_w = self.w[indices]
        return (ce * sample_w).mean()
