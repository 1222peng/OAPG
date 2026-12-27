from __future__ import annotations

import json
import os
from typing import Any

import torch
from torch.utils.data import Dataset


def load_jsonl(path: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def load_metadata(data_dir: str) -> dict[str, Any]:
    with open(os.path.join(data_dir, "metadata.json"), "r", encoding="utf-8") as f:
        return json.load(f)


def build_label_map(labels: list[Any]) -> dict[Any, int]:
    ordered = sorted(labels, key=lambda x: (str(type(x)), x))
    return {lab: i for i, lab in enumerate(ordered)}


def find_label(record: dict[str, Any]) -> Any:
    for key in ("label", "labels", "difficulty", "level", "class"):
        if key in record:
            return record[key]
    raise KeyError(f"No label field found: {list(record.keys())}")


class BertClsDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer,
        label_map: dict[Any, int],
        max_len: int = 512,
    ) -> None:
        self.records = records
        self.tok = tokenizer
        self.label_map = label_map
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        rec = self.records[idx]
        enc = self.tok(
            rec["text"],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(self.label_map[find_label(rec)], dtype=torch.long),
            "idx": torch.tensor(idx, dtype=torch.long),
        }


def collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key in batch[0]:
        out[key] = torch.stack([b[key] for b in batch], dim=0)
    return out
