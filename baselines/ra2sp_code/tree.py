"""Binary classification tree utilities for RA2SP (Chen 等, 2025).

Each of ``N`` categories is mapped to a binary sequence of length
``depth = ceil(log2(N))`` by taking the MSB-first base-2 representation
of its 0-indexed position. When ``N`` is not a power of two, some
leaves are unused; the inference routine handles this by forcing the
decision to the non-empty subtree.

For each ground-truth category we also generate a (depth, N) multi-hot
target where ``m[t, i] = 1`` iff category ``i`` shares the first ``t+1``
bits of the ground-truth bit sequence (i.e. cat ``i`` is still active
at depth ``t+1``).
"""
from __future__ import annotations

import math
from typing import List

import torch


def compute_tree_depth(num_labels: int) -> int:
    if num_labels <= 1:
        return 1
    return int(math.ceil(math.log2(num_labels)))


def label_to_bits(label_idx: int, depth: int) -> List[int]:
    """MSB-first bit decomposition of ``label_idx`` with ``depth`` bits."""
    return [(label_idx >> (depth - 1 - t)) & 1 for t in range(depth)]


def bits_to_label(bits: List[int]) -> int:
    idx = 0
    for b in bits:
        idx = idx * 2 + int(b)
    return idx


def all_category_bits(num_labels: int, depth: int) -> torch.Tensor:
    """Returns a (num_labels, depth) long tensor of bit decompositions."""
    rows = [label_to_bits(i, depth) for i in range(num_labels)]
    return torch.tensor(rows, dtype=torch.long)


def ground_truth_sequences(label_idx: int, num_labels: int, depth: int):
    """Returns (binary_seq, multi_hot) both as tensors.

    - binary_seq: (depth,) long, ground truth path code at each tree level.
    - multi_hot : (depth, num_labels) float, ``m[t, i] = 1`` iff cat i
      still survives at level t (inclusive).
    """
    gt_bits = label_to_bits(label_idx, depth)
    cat_bits = all_category_bits(num_labels, depth)  # (N, depth)
    multi_hot = torch.zeros(depth, num_labels, dtype=torch.float)
    for t in range(depth):
        prefix_gt = torch.tensor(gt_bits[: t + 1], dtype=torch.long)
        prefix_cat = cat_bits[:, : t + 1]
        match = (prefix_cat == prefix_gt.unsqueeze(0)).all(dim=1)
        multi_hot[t] = match.float()
    return torch.tensor(gt_bits, dtype=torch.long), multi_hot
