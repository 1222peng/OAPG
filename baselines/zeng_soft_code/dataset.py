"""Dataset utilities for Zeng et al. soft-label ordinal-regression reproduction.

Each processed_data/<name>/{train,dev,test}.jsonl entry is expected to have
a text field (one of text/content/sentence/document/raw_text) and a label
field (one of label/labels/level/grade/difficulty/class/target/y), plus a
meta.json describing dataset name / language / ordered label list.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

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


class SoftLabelDataset(Dataset):
    """Tokenises texts lazily; returns raw input_ids/attention_mask + label.

    `idx` keeps the original index so downstream code can align predictions
    back to records if needed.
    """

    def __init__(self, records, tokenizer, label_map: Dict, max_len: int = 512):
        self.records = records
        self.tokenizer = tokenizer
        self.label_map = label_map
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx):
        r = self.records[idx]
        text = find_text(r)
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_len,
            padding=False, return_tensors=None,
        )
        label = self.label_map[find_label(r)]
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": label,
            "idx": idx,
        }


def collate(batch):
    max_len = max(len(b["input_ids"]) for b in batch)
    input_ids = torch.zeros(len(batch), max_len, dtype=torch.long)
    attn = torch.zeros(len(batch), max_len, dtype=torch.long)
    labels = torch.zeros(len(batch), dtype=torch.long)
    idx = torch.zeros(len(batch), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        input_ids[i, :L] = torch.tensor(b["input_ids"], dtype=torch.long)
        attn[i, :L] = torch.tensor(b["attention_mask"], dtype=torch.long)
        labels[i] = b["label"]
        idx[i] = b["idx"]
    return {
        "input_ids": input_ids,
        "attention_mask": attn,
        "label": labels,
        "idx": idx,
    }
