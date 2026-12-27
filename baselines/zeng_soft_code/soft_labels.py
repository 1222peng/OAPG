from __future__ import annotations

import numpy as np
import torch


def soft_label_matrix(
    num_classes: int, kind: str = "gaussian", sigma: float = 1.0, tau: float = 1.0
) -> np.ndarray:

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

    Mt = torch.as_tensor(M, dtype=torch.float32, device=labels.device)
    return Mt[labels]


def kl_soft_loss(logits: torch.Tensor, q: torch.Tensor) -> torch.Tensor:

    logp = torch.log_softmax(logits, dim=-1)
    return -(q * logp).sum(dim=-1).mean()
