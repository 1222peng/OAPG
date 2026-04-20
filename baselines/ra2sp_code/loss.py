"""PMBCE loss: Binary cross-entropy with a penalty-mechanism weight.

Given logits ``z_{t,i}`` for time step t and category i, we use a
temperature-smoothed sigmoid

    sigma(u, T) = 1 / (1 + exp(-u / T)),   T = 2.5

and compute, for each (t, i):

    BCE_{t,i} = -[m_{t,i} log p_{t,i} + (1 - m_{t,i}) log(1 - p_{t,i})]
    M_{t,i}   = 1                    if m_{t-1,i} == 1   (cat i was still active)
                beta                  otherwise            (eliminated)

with ``m_{-1} = 1`` for all i (no elimination at step 0).
The final loss is the mean of M * BCE.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def pmbce_loss(
    logits: torch.Tensor,     # (B, T, N)
    multi_hot: torch.Tensor,  # (B, T, N) float targets
    beta: float = 0.9,
    temperature: float = 2.5,
    eps: float = 1e-7,
) -> torch.Tensor:
    probs = torch.sigmoid(logits / temperature).clamp(min=eps, max=1.0 - eps)
    bce = -(multi_hot * torch.log(probs) + (1.0 - multi_hot) * torch.log(1.0 - probs))

    # Penalty weight at step t depends on m_{t-1}: 1 if still active, beta if eliminated.
    # At t = 0 we use all-ones (no elimination yet).
    B, T, N = multi_hot.shape
    prev = torch.ones_like(multi_hot)
    if T > 1:
        prev[:, 1:, :] = multi_hot[:, :-1, :]
    weight = torch.where(prev > 0.5, torch.ones_like(prev), torch.full_like(prev, beta))

    return (weight * bce).mean()
