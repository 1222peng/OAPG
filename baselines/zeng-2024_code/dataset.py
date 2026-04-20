"""Dataset utilities for InterpretARA reproduction."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset

from features import extract_and_interpret, split_segments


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
    raise KeyError(f"No label field found in record: {list(record.keys())}")


class ReadabilityDataset(Dataset):
    """Tokenizes each example into three views: document, segments, linguistic."""

    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer,
        language: str,
        label_map: Dict[Any, int],
        num_segments: int = 3,
        max_doc_len: int = 512,
        max_seg_len: int = 256,
        max_ling_len: int = 256,
    ) -> None:
        self.records = records
        self.tok = tokenizer
        self.language = language
        self.label_map = label_map
        self.num_segments = num_segments
        self.max_doc_len = max_doc_len
        self.max_seg_len = max_seg_len
        self.max_ling_len = max_ling_len

    def __len__(self) -> int:
        return len(self.records)

    def _tokenize(self, text: str, max_len: int) -> Dict[str, torch.Tensor]:
        enc = self.tok(
            text,
            truncation=True,
            max_length=max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {k: v.squeeze(0) for k, v in enc.items()}

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        text = rec["text"]
        label = self.label_map[_find_label(rec)]

        _, ling_text = extract_and_interpret(text, self.language)
        segments = split_segments(text, self.num_segments, self.language)

        doc = self._tokenize(text, self.max_doc_len)
        ling = self._tokenize(ling_text, self.max_ling_len)
        seg_encs = [self._tokenize(s, self.max_seg_len) for s in segments]

        seg_ids = torch.stack([e["input_ids"] for e in seg_encs], dim=0)
        seg_mask = torch.stack([e["attention_mask"] for e in seg_encs], dim=0)
        sample = {
            "doc_input_ids": doc["input_ids"],
            "doc_attention_mask": doc["attention_mask"],
            "seg_input_ids": seg_ids,
            "seg_attention_mask": seg_mask,
            "ling_input_ids": ling["input_ids"],
            "ling_attention_mask": ling["attention_mask"],
            "label": torch.tensor(label, dtype=torch.long),
        }
        return sample


def collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key in batch[0]:
        out[key] = torch.stack([b[key] for b in batch], dim=0)
    return out
