"""Train and evaluate RA2SP on one dataset with one seed.

Example:
    python train.py --data_dir ../processed_data/cambridge --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from dataset import RA2SPDataset, build_label_map, collate, load_jsonl, load_metadata
from loss import pmbce_loss
from metrics import compute_metrics, format_metrics
from model import RA2SP


# Language -> model routing (same as the InterpretARA pipeline).
MODEL_BY_LANG = {
    "en": "bert-base-uncased",
    "zh": "/home/wang/item/Lee_2021/bert-base-chinese",
}

# Per-dataset training config aligned with Table 2 of the RA2SP paper.
DATASET_CONFIG: Dict[str, Dict[str, Any]] = {
    "weebit":         {"batch_size": 32, "epochs": 60, "lr": 4e-5},
    "cambridge":      {"batch_size": 8, "epochs": 80, "lr": 4e-5},
    "onestopenglish": {"batch_size": 16, "epochs": 20, "lr": 1e-5},
    "cmer":           {"batch_size": 32, "epochs": 20, "lr": 4e-5},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def train_epoch(model, loader, device, optimizer, scheduler, beta, temperature) -> Dict[str, float]:
    model.train()
    total = 0.0
    n = 0
    ys: List[int] = []
    yp: List[int] = []
    for batch in loader:
        batch = move_to_device(batch, device)
        logits = model.forward_teacher(
            batch["input_ids"], batch["attention_mask"], batch["gt_bits"]
        )  # (B, T, N)
        loss = pmbce_loss(logits, batch["multi_hot"], beta=beta, temperature=temperature)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        bs = batch["label"].size(0)
        total += loss.item() * bs
        n += bs
        # Training-time prediction (teacher-forced) gives a quick sanity metric.
        ys.extend(batch["label"].detach().cpu().tolist())
        # Use argmax over the last decoder step's logits as a rough training
        # estimate (not the masked-decision output).
        yp.extend(logits[:, -1, :].argmax(dim=-1).detach().cpu().tolist())
    m = compute_metrics(ys, yp)
    m["loss"] = total / max(n, 1)
    return m


@torch.no_grad()
def evaluate(model, loader, device, beta, temperature) -> Dict[str, Any]:
    model.eval()
    ys: List[int] = []
    yp: List[int] = []
    total = 0.0
    n = 0
    for batch in loader:
        batch = move_to_device(batch, device)
        # For loss bookkeeping use teacher-forced logits.
        tf_logits = model.forward_teacher(
            batch["input_ids"], batch["attention_mask"], batch["gt_bits"]
        )
        loss = pmbce_loss(tf_logits, batch["multi_hot"], beta=beta, temperature=temperature)
        bs = batch["label"].size(0)
        total += loss.item() * bs
        n += bs
        # Autoregressive inference with masked decision strategy.
        out = model.predict(batch["input_ids"], batch["attention_mask"])
        ys.extend(batch["label"].detach().cpu().tolist())
        yp.extend(out["pred_label"].detach().cpu().tolist())
    m = compute_metrics(ys, yp)
    m["loss"] = total / max(n, 1)
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--eval_batch_size", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--beta", type=float, default=0.9)
    ap.add_argument("--temperature", type=float, default=2.5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--encoder_layers", type=int, default=2)
    ap.add_argument("--decoder_layers", type=int, default=2)
    ap.add_argument("--num_heads", type=int, default=8)
    ap.add_argument("--output_dir", default="../outputs_ra2sp")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0,
                    help="GPU device index (use -1 to force CPU).")
    args = ap.parse_args()

    set_seed(args.seed)

    meta = load_metadata(args.data_dir)
    name = meta["dataset"]
    language = meta["language"]
    cfg = DATASET_CONFIG.get(name, {})
    batch_size = args.batch_size or cfg.get("batch_size", 16)
    eval_bs = args.eval_batch_size or batch_size
    epochs = args.epochs or cfg.get("epochs", 20)
    lr = args.lr or cfg.get("lr", 2e-5)
    model_name = args.model_name or MODEL_BY_LANG[language]
    print(f"[RA2SP/{name}/seed={args.seed}] lang={language} model={model_name} "
          f"epochs={epochs} bs={batch_size} lr={lr} beta={args.beta} T={args.temperature}")

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    print(f"  using device: {device}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_records = load_jsonl(os.path.join(args.data_dir, "train.jsonl"))
    dev_records = load_jsonl(os.path.join(args.data_dir, "dev.jsonl"))
    test_records = load_jsonl(os.path.join(args.data_dir, "test.jsonl"))

    label_map = build_label_map(meta["labels"])
    num_labels = len(label_map)

    def make_ds(records):
        return RA2SPDataset(records, tokenizer, label_map, num_labels, max_len=args.max_len)

    train_loader = DataLoader(make_ds(train_records), batch_size=batch_size, shuffle=True,
                              num_workers=args.num_workers, collate_fn=collate, drop_last=False)
    dev_loader = DataLoader(make_ds(dev_records), batch_size=eval_bs, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate)
    test_loader = DataLoader(make_ds(test_records), batch_size=eval_bs, shuffle=False,
                             num_workers=args.num_workers, collate_fn=collate)

    model = RA2SP(
        model_name_or_path=model_name,
        num_labels=num_labels,
        encoder_layers=args.encoder_layers,
        decoder_layers=args.decoder_layers,
        num_heads=args.num_heads,
        temperature=args.temperature,
        beta=args.beta,
    ).to(device)
    print(f"  depth (tree levels) = {model.depth}  num_labels={num_labels}")

    no_decay = ("bias", "LayerNorm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)], "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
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
        tr = train_epoch(model, train_loader, device, optimizer, scheduler, args.beta, args.temperature)
        dv = evaluate(model, dev_loader, device, args.beta, args.temperature)
        print(f"  epoch {epoch:02d}  train_loss={tr['loss']:.4f}  "
              f"|  dev: {format_metrics(dv)} loss={dv['loss']:.4f}")
        if dv["f1"] > best_dev_f1:
            best_dev_f1 = dv["f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    te = evaluate(model, test_loader, device, args.beta, args.temperature)
    print(f"[RA2SP/{name}/seed={args.seed}] BEST dev epoch={best_epoch} f1={best_dev_f1*100:.2f}")
    print(f"[RA2SP/{name}/seed={args.seed}] TEST  {format_metrics(te)}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{name}_seed{args.seed}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "ra2sp",
            "dataset": name,
            "language": language,
            "seed": args.seed,
            "model_name": model_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "beta": args.beta,
            "temperature": args.temperature,
            "tree_depth": model.depth,
            "num_labels": num_labels,
            "best_dev_epoch": best_epoch,
            "best_dev_f1": best_dev_f1,
            "test": te,
        }, f, indent=2, ensure_ascii=False)
    print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
