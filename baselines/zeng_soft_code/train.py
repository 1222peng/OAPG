"""Zeng et al. reproduction: "Enhancing ARA with Pre-training and Soft
Labels for Ordinal Regression".

Two-stage pipeline (paper \u00a73):
  1) Domain-adaptive masked-LM pre-training (DAPT) on the task's own
     training texts \u2192 adapt BERT to the readability-assessment domain.
  2) Fine-tune a BERT-based classifier with *soft* ordinal labels
     q_i \u221d exp(-(i - y)^2 / (2 \u03c3^2)) and KL-divergence loss, instead of
     a one-hot cross entropy.  Argmax of the softmax at test time.

Reports Accuracy / macro Pre / Rec / F1 / QWK.  Three seeds: 13 / 42 / 2024.

Example:
    python train.py --data_dir ../processed_data/cambridge --seed 42 --gpu 0
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from dataset import (
    SoftLabelDataset, build_label_map, collate, find_label, find_text,
    load_jsonl, load_metadata,
)
from metrics import compute_metrics, format_metrics
from pretrain import dapt
from soft_labels import kl_soft_loss, soft_label_matrix, soft_targets


# Language -> model routing (same as the other reproductions in this repo).
MODEL_BY_LANG = {
    "en": "bert-base-uncased",
    "zh": "/home/wang/item/Lee_2021/bert-base-chinese",
}

# Per-dataset defaults.  \u03c3 (sigma) is the Gaussian width controlling how
# much probability mass the soft label leaks to neighbouring ordinal
# classes; larger \u03c3 -> smoother labels (helps when classes are very close).
DATASET_CONFIG: Dict[str, Dict[str, Any]] = {
    "weebit":         {"batch_size": 16, "epochs": 5, "lr": 2e-5,
                       "sigma": 1.0, "pretrain_epochs": 1},
    "cambridge":      {"batch_size": 16, "epochs": 20, "lr": 2e-5,
                       "sigma": 1.0, "pretrain_epochs": 1},
    "onestopenglish": {"batch_size": 16, "epochs": 5, "lr": 2e-5,
                       "sigma": 0.7, "pretrain_epochs": 1},
    "cmer":           {"batch_size": 16, "epochs": 5, "lr": 2e-5,
                       "sigma": 1.5, "pretrain_epochs": 1},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, trues = [], []
    for batch in loader:
        labels = batch["label"]
        inp = {k: v.to(device) for k, v in batch.items()
               if k not in ("idx", "label")}
        logits = model(**inp).logits
        preds.extend(logits.argmax(-1).cpu().tolist())
        trues.extend(labels.tolist())
    return compute_metrics(trues, preds), preds, trues


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--soft_kind", default="gaussian",
                    choices=["gaussian", "exp", "hard"],
                    help="'hard' disables soft labels (one-hot CE baseline).")
    ap.add_argument("--sigma", type=float, default=None,
                    help="Gaussian width for soft labels.")
    ap.add_argument("--tau", type=float, default=1.0,
                    help="Decay for 'exp'-style soft labels.")
    ap.add_argument("--pretrain_epochs", type=int, default=None,
                    help="MLM DAPT epochs on train split (0 = skip).")
    ap.add_argument("--pretrain_lr", type=float, default=5e-5)
    ap.add_argument("--output_dir", default="../outputs_zeng_soft")
    ap.add_argument("--model_name", default=None)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0, help="GPU index; -1 = CPU.")
    args = ap.parse_args()

    set_seed(args.seed)

    meta = load_metadata(args.data_dir)
    name = meta["dataset"]
    language = meta["language"]
    cfg = DATASET_CONFIG.get(name, {})
    batch_size = args.batch_size or cfg.get("batch_size", 16)
    epochs = args.epochs or cfg.get("epochs", 5)
    lr = args.lr or cfg.get("lr", 2e-5)
    sigma = args.sigma if args.sigma is not None else cfg.get("sigma", 1.0)
    pretrain_epochs = (args.pretrain_epochs
                       if args.pretrain_epochs is not None
                       else cfg.get("pretrain_epochs", 1))
    model_name = args.model_name or MODEL_BY_LANG[language]

    print(f"[Zeng-Soft/{name}/seed={args.seed}] lang={language} "
          f"model={model_name}  epochs={epochs}  bs={batch_size}  lr={lr}  "
          f"soft={args.soft_kind}  sigma={sigma}  tau={args.tau}  "
          f"dapt_epochs={pretrain_epochs}")

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    print(f"  using device: {device}")

    train_records = load_jsonl(os.path.join(args.data_dir, "train.jsonl"))
    dev_records = load_jsonl(os.path.join(args.data_dir, "dev.jsonl"))
    test_records = load_jsonl(os.path.join(args.data_dir, "test.jsonl"))
    label_map = build_label_map(meta["labels"])
    num_labels = len(label_map)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # -------- Stage 1: Domain-adaptive MLM pre-training -------- #
    base_ckpt = model_name
    if pretrain_epochs and pretrain_epochs > 0:
        print(f"  >> Stage 1: MLM DAPT ({pretrain_epochs} epochs) "
              f"on train split ...")
        train_texts_pt = [find_text(r) for r in train_records]
        save_dir = os.path.join(
            args.output_dir, "_dapt_cache", f"{name}_seed{args.seed}",
        )
        base_ckpt = dapt(
            model_name=model_name,
            texts=train_texts_pt,
            tokenizer=tokenizer,
            device=device,
            epochs=pretrain_epochs,
            batch_size=batch_size,
            lr=args.pretrain_lr,
            max_len=args.max_len,
            save_dir=save_dir,
        )
        print(f"    DAPT checkpoint -> {base_ckpt}")
    else:
        print("  >> Stage 1: skipping DAPT (pretrain_epochs=0)")

    # -------- Stage 2: Fine-tune classifier with soft labels -------- #
    print("  >> Stage 2: fine-tuning with soft-label ordinal regression ...")
    model = AutoModelForSequenceClassification.from_pretrained(
        base_ckpt, num_labels=num_labels,
    ).to(device)

    ds_train = SoftLabelDataset(train_records, tokenizer, label_map,
                                max_len=args.max_len)
    ds_dev = SoftLabelDataset(dev_records, tokenizer, label_map,
                              max_len=args.max_len)
    ds_test = SoftLabelDataset(test_records, tokenizer, label_map,
                               max_len=args.max_len)
    train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                              collate_fn=collate, num_workers=args.num_workers)
    dev_loader = DataLoader(ds_dev, batch_size=batch_size, shuffle=False,
                            collate_fn=collate, num_workers=args.num_workers)
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False,
                             collate_fn=collate, num_workers=args.num_workers)

    if args.soft_kind == "hard":
        M = np.eye(num_labels, dtype=np.float32)
    else:
        M = soft_label_matrix(num_labels, kind=args.soft_kind,
                              sigma=sigma, tau=args.tau)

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

    best_f1 = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in train_loader:
            labels = batch["label"].to(device)
            inp = {k: v.to(device) for k, v in batch.items()
                   if k not in ("idx", "label")}
            logits = model(**inp).logits
            q = soft_targets(labels, M)
            loss = kl_soft_loss(logits, q)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            bs = labels.size(0)
            tot += loss.item() * bs
            n += bs
        dev_m, _, _ = evaluate(model, dev_loader, device)
        print(f"    [FT] epoch {ep:02d}  train_loss={tot / max(n, 1):.4f}  "
              f"dev: {format_metrics(dev_m)}")
        if dev_m["f1"] > best_f1:
            best_f1 = dev_m["f1"]
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    test_m, _, _ = evaluate(model, test_loader, device)
    print(f"[Zeng-Soft/{name}/seed={args.seed}] TEST : "
          f"{format_metrics(test_m)}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{name}_seed{args.seed}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "zeng-soft-ordinal",
            "dataset": name,
            "language": language,
            "seed": args.seed,
            "model_name": model_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "soft_kind": args.soft_kind,
            "sigma": sigma,
            "tau": args.tau,
            "pretrain_epochs": pretrain_epochs,
            "best_dev_f1": best_f1,
            "test": test_m,
        }, f, indent=2, ensure_ascii=False)
    print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
