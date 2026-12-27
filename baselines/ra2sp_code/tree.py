from __future__ import annotations

import math

import torch


def compute_tree_depth(num_labels: int) -> int:
    if num_labels <= 1:
        return 1
    return math.ceil(math.log2(num_labels))


def label_to_bits(label_idx: int, depth: int) -> list[int]:

    return [(label_idx >> (depth - 1 - t)) & 1 for t in range(depth)]


def bits_to_label(bits: list[int]) -> int:
    idx = 0
    for b in bits:
        idx = idx * 2 + int(b)
    return idx


def all_category_bits(num_labels: int, depth: int) -> torch.Tensor:

    rows = [label_to_bits(i, depth) for i in range(num_labels)]
    return torch.tensor(rows, dtype=torch.long)


def ground_truth_sequences(label_idx: int, num_labels: int, depth: int):

    gt_bits = label_to_bits(label_idx, depth)
    cat_bits = all_category_bits(num_labels, depth)
    multi_hot = torch.zeros(depth, num_labels, dtype=torch.float)
    for t in range(depth):
        prefix_gt = torch.tensor(gt_bits[: t + 1], dtype=torch.long)
        prefix_cat = cat_bits[:, : t + 1]
        match = (prefix_cat == prefix_gt.unsqueeze(0)).all(dim=1)
        multi_hot[t] = match.float()
    return torch.tensor(gt_bits, dtype=torch.long), multi_hot
