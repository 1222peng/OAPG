"""Soft labels for ordinal regression (Zeng et al.).

Given K ordered classes {0, 1, ..., K-1} and a true class y, build a target
distribution q over all K classes such that q_i increases as |i - y|
decreases.  Two parameterisations (both are normalised to sum to 1):

    gaussian :  q_i \u221d exp(-(i - y)^2 / (2 \u03c3^2))
    exp      :  q_i \u221d exp(-|i - y| / \u03c4)

The Gaussian form is the one used in the paper (continuous ordinal label
smoothing).  \u03c3 controls how much probability mass leaks to neighbouring
classes; \u03c3 \u2192 0 reduces to a one-hot hard label.

Loss is the KL divergence KL(q \u2016 p) between the soft target q and the
predicted softmax p.  Since H(q) is constant w.r.t. model parameters, we
minimise the cross-entropy form \u2212 \u2211 q log p.
"""
from __future__ import annotations

import numpy as np
import torch


def soft_label_matrix(num_classes: int, kind: str = "gaussian",
                      sigma: float = 1.0, tau: float = 1.0) -> np.ndarray:
    """Return an (K, K) matrix whose row y is the soft target for class y."""
    K = int(num_classes)
    idx = np.arange(K, dtype=np.float32)
    M = np.zeros((K, K), dtype=np.float32)
    for y in range(K):
        if kind == "gaussian":
            w = np.exp(-((idx - y) ** 2) / (2.0 * float(sigma) ** 2))
        elif kind == "exp":
            w = np.exp(-np.abs(idx - y) / float(tau))
        else:
            raise ValueError(f"Unknown soft-label kind: {kind}")
        M[y] = w / w.sum()
    return M


def soft_targets(labels: torch.Tensor, M: np.ndarray) -> torch.Tensor:
    """Gather soft targets for a batch of integer labels."""
    Mt = torch.as_tensor(M, dtype=torch.float32, device=labels.device)
    return Mt[labels]  # (B, K)


def kl_soft_loss(logits: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Cross-entropy with a soft target distribution q (minibatch mean)."""
    logp = torch.log_softmax(logits, dim=-1)
    return -(q * logp).sum(dim=-1).mean()
