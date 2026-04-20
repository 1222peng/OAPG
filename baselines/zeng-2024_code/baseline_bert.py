"""Plain BERT baseline: fine-tune ``AutoModelForSequenceClassification``
directly on the four readability corpora.

Same data loader, same language routing (en -> bert-base-uncased,
zh -> /home/wang/item/Lee_2021/bert-base-chinese), same metrics
(Acc / Pre / Rec / F1 / QWK), same seeds (13 / 42 / 2024) as the
InterpretARA pipeline.

Example:
    python baseline_bert.py --data_dir ../processed_data/cambridge --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from dataset import build_label_map, load_jsonl, load_metadata
from metrics import compute_metrics, format_metrics


# Language -> model routing (same as the main pipeline).
MODEL_BY_LANG = {
    "en": "bert-base-uncased",
    "zh": "/home/wang/item/Lee_2021/bert-base-chinese",
}

# Default per-dataset training setup for the plain BERT baseline.
# Epochs follow the paper's Table 3 (10 for cmer, 30 for the others);
# learning rate is the BERT default used by the paper's BERT baseline (2e-5).
DATASET_CONFIG: Dict[str, Dict[str, Any]] = {
    "weebit": {"epochs": 30, "lr": 2e-5},
    "cambridge": {"epochs": 30, "lr": 2e-5},
    "onestopenglish": {"epochs": 30, "lr": 2e-5},
    "cmer": {"epochs": 10, "lr": 2e-5},
}


def _find_label(record: Dict[str, Any]) -> Any:
    for key in ("label", "labels", "difficulty", "level", "class"):
        if key in record:
            return record[key]
    raise KeyError(f"No label field found in record: {list(record.keys())}")


class PlainDataset(Dataset):
    def __init__(
        self,
        records: List[Dict[str, Any]],
        tokenizer,
        label_map: Dict[Any, int],
        max_len: int = 512,
    ) -> None:
        self.records = records
        self.tok = tokenizer
        self.label_map = label_map
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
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
            "label": torch.tensor(self.label_map[_find_label(rec)], dtype=torch.long),
        }


def collate(batch):
    out = {}
    for key in batch[0]:
        out[key] = torch.stack([b[key] for b in batch], dim=0)
    return out


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, device, optimizer=None, scheduler=None) -> Dict[str, Any]:
    train = optimizer is not None
    model.train(train)
    total = 0.0
    n = 0
    ys: List[int] = []
    yp: List[int] = []
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            labels = batch.pop("label")
            out = model(**batch, labels=labels)
            loss = out.loss
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            bs = labels.size(0)
            total += loss.item() * bs
            n += bs
            ys.extend(labels.detach().cpu().tolist())
            yp.extend(out.logits.argmax(dim=-1).detach().cpu().tolist())
    m = compute_metrics(ys, yp)
    m["loss"] = total / max(n, 1)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--eval_batch_size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--output_dir", default="../outputs_baseline")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--num_workers", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)

    meta = load_metadata(args.data_dir)
    name = meta["dataset"]
    language = meta["language"]
    cfg = DATASET_CONFIG.get(name, {})
    epochs = args.epochs or cfg.get("epochs", 10)
    lr = args.lr or cfg.get("lr", 2e-5)
    model_name = args.model_name or MODEL_BY_LANG[language]
    print(f"[baseline/{name}/seed={args.seed}] language={language} "
          f"model={model_name} epochs={epochs} lr={lr}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_records = load_jsonl(os.path.join(args.data_dir, "train.jsonl"))
    dev_records = load_jsonl(os.path.join(args.data_dir, "dev.jsonl"))
    test_records = load_jsonl(os.path.join(args.data_dir, "test.jsonl"))

    label_map = build_label_map(meta["labels"])
    num_labels = len(label_map)

    def make_ds(records):
        return PlainDataset(records, tokenizer, label_map, max_len=args.max_len)

    train_loader = DataLoader(make_ds(train_records), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.num_workers, collate_fn=collate)
    dev_loader = DataLoader(make_ds(dev_records), batch_size=args.eval_batch_size,
                            shuffle=False, num_workers=args.num_workers, collate_fn=collate)
    test_loader = DataLoader(make_ds(test_records), batch_size=args.eval_batch_size,
                             shuffle=False, num_workers=args.num_workers, collate_fn=collate)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    ).to(device)

    no_decay = ("bias", "LayerNorm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped, lr=lr)
    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    best_dev_f1 = -1.0
    best_state = None
    best_epoch = -1
    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, train_loader, device, optimizer, scheduler)
        dv = run_epoch(model, dev_loader, device)
        print(f"  epoch {epoch:02d}  train: {format_metrics(tr)} loss={tr['loss']:.4f}  "
              f"|  dev: {format_metrics(dv)}")
        if dv["f1"] > best_dev_f1:
            best_dev_f1 = dv["f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    te = run_epoch(model, test_loader, device)
    print(f"[baseline/{name}/seed={args.seed}] BEST dev epoch={best_epoch} "
          f"f1={best_dev_f1*100:.2f}")
    print(f"[baseline/{name}/seed={args.seed}] TEST  {format_metrics(te)}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{name}_seed{args.seed}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "bert-baseline",
            "dataset": name,
            "language": language,
            "seed": args.seed,
            "model_name": model_name,
            "epochs": epochs,
            "lr": lr,
            "best_dev_epoch": best_epoch,
            "best_dev_f1": best_dev_f1,
            "test": te,
        }, f, indent=2, ensure_ascii=False)
    print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
