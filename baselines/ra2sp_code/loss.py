from __future__ import annotations

import torch


def pmbce_loss(
    logits: torch.Tensor,
    multi_hot: torch.Tensor,
    beta: float = 0.9,
    temperature: float = 2.5,
    eps: float = 1e-7,
) -> torch.Tensor:
    probs = torch.sigmoid(logits / temperature).clamp(min=eps, max=1.0 - eps)
    bce = -(multi_hot * torch.log(probs) + (1.0 - multi_hot) * torch.log(1.0 - probs))

    _B, T, _N = multi_hot.shape
    prev = torch.ones_like(multi_hot)
    if T > 1:
        prev[:, 1:, :] = multi_hot[:, :-1, :]
    weight = torch.where(prev > 0.5, torch.ones_like(prev), torch.full_like(prev, beta))

    return (weight * bce).mean()
