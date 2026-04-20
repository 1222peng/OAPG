"""Dataset utilities for Li et al. (2022) unified model.

Each example carries (input_ids, attention_mask, feature_vector, label,
idx).  ``idx`` is the sample's position within the original training
list, used by the length-balanced loss to look up its per-sample weight.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset


TEXT_KEYS = ("text", "content", "sentence", "document", "raw_text")
LABEL_KEYS = ("label", "labels", "level", "grade", "difficulty",
              "class", "target", "y")


def load_jsonl(path: str) -> List[dict]:
    recs: List[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            recs.append(json.loads(line))
    return recs


def load_metadata(data_dir: str) -> dict:
    with open(os.path.join(data_dir, "metadata.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def find_text(rec: dict) -> str:
    for k in TEXT_KEYS:
        if k in rec:
            return rec[k]
    raise KeyError(f"No text field in record; tried {TEXT_KEYS}")


def find_label(rec: dict):
    for k in LABEL_KEYS:
        if k in rec:
            return rec[k]
    raise KeyError(f"No label field in record; tried {LABEL_KEYS}")


def build_label_map(labels: List) -> Dict:
    return {lab: i for i, lab in enumerate(labels)}


class Li2022Dataset(Dataset):
    def __init__(self, records, features: np.ndarray, tokenizer,
                 label_map: Dict, max_len: int = 512):
        assert len(records) == features.shape[0], \
            "feature matrix rows must match records"
        self.records = records
        self.features = features
        self.tokenizer = tokenizer
        self.label_map = label_map
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        enc = self.tokenizer(
            find_text(r), truncation=True, max_length=self.max_len,
            padding=False, return_tensors=None,
        )
        label = self.label_map[find_label(r)]
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "features": self.features[idx].astype(np.float32),
            "label": label,
            "idx": idx,
        }


def collate(batch):
    max_len = max(len(b["input_ids"]) for b in batch)
    n_feat = batch[0]["features"].shape[0]
    input_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    attn = torch.zeros(len(batch), max_len, dtype=torch.long)
    feats = torch.zeros(len(batch), n_feat, dtype=torch.float32)
    labels = torch.zeros(len(batch), dtype=torch.long)
    idx = torch.zeros(len(batch), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        input_ids[i, :L] = torch.tensor(b["input_ids"], dtype=torch.long)
        attn[i, :L] = torch.tensor(b["attention_mask"], dtype=torch.long)
        feats[i] = torch.as_tensor(b["features"])
        labels[i] = b["label"]
        idx[i] = b["idx"]
    return {
        "input_ids": input_ids,
        "attention_mask": attn,
        "features": feats,
        "label": labels,
        "idx": idx,
    }
