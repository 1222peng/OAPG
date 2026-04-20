"""Domain-adaptive MLM pre-training (DAPT) on the in-domain training texts.

Following Zeng et al., we run a small number of masked-LM epochs over the
task's own training set before fine-tuning.  This adapts the BERT encoder
to the readability-assessment domain; the fine-tuning stage then warm-
starts from the saved encoder and attaches a fresh classification head.
"""
from __future__ import annotations

import os
from typing import List

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForMaskedLM, DataCollatorForLanguageModeling


class _TextDataset(Dataset):
    def __init__(self, texts: List[str], tokenizer, max_len: int = 512):
        self.encs = [
            tokenizer(t, truncation=True, max_length=max_len, padding=False)
            for t in texts
        ]

    def __len__(self) -> int:
        return len(self.encs)

    def __getitem__(self, i):
        e = self.encs[i]
        return {
            "input_ids": e["input_ids"],
            "attention_mask": e["attention_mask"],
        }


def dapt(model_name: str,
         texts: List[str],
         tokenizer,
         device: torch.device,
         epochs: int = 1,
         batch_size: int = 8,
         lr: float = 5e-5,
         mlm_prob: float = 0.15,
         max_len: int = 512,
         save_dir: str = "./_dapt_cache") -> str:
    """Run a short MLM adaptation and return the path to the saved encoder."""
    mlm = AutoModelForMaskedLM.from_pretrained(model_name).to(device)
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=mlm_prob,
    )
    ds = _TextDataset(texts, tokenizer, max_len=max_len)
    loader = DataLoader(
        ds, batch_size=batch_size, shuffle=True, collate_fn=collator,
    )

    optim = torch.optim.AdamW(mlm.parameters(), lr=lr)
    mlm.train()
    for ep in range(1, epochs + 1):
        tot, n = 0.0, 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = mlm(**batch)
            optim.zero_grad()
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(mlm.parameters(), 1.0)
            optim.step()
            bs = batch["input_ids"].size(0)
            tot += out.loss.item() * bs
            n += bs
        print(f"    [DAPT] epoch {ep:02d}  mlm_loss={tot / max(n, 1):.4f}")

    os.makedirs(save_dir, exist_ok=True)
    mlm.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    del mlm
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return save_dir
