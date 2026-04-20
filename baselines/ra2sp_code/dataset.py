"""Dataset utilities for RA2SP."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset

from tree import compute_tree_depth, ground_truth_sequences


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def load_metadata(data_dir: str) -> Dict[str, Any]:
    with open(os.path.join(data_dir, "metadata.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def build_label_map(labels: List[Any]) -> Dict[Any, int]:
    ordered = sorted(labels, key=lambda x: (str(type(x)), x))
    return {lab: i for i, lab in enumerate(ordered)}


def _find_label(record: Dict[str, Any]) -> Any:
    for key in ("label", "labels", "difficulty", "level", "class"):
        if key in record:
            return record[key]
    raise KeyError(f"No label field found: {list(record.keys())}")


class RA2SPDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer,
        label_map: Dict[Any, int],
        num_labels: int,
        max_len: int = 512,
    ) -> None:
        self.records = records
        self.tok = tokenizer
        self.label_map = label_map
        self.num_labels = num_labels
        self.depth = compute_tree_depth(num_labels)
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        label_idx = self.label_map[_find_label(rec)]
        enc = self.tok(
            rec["text"],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        bits, m = ground_truth_sequences(label_idx, self.num_labels, self.depth)
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(label_idx, dtype=torch.long),
            "gt_bits": bits,          # (depth,)
            "multi_hot": m,           # (depth, num_labels)
        }


def collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key in batch[0]:
        out[key] = torch.stack([b[key] for b in batch], dim=0)
    return out
