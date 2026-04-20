"""Li et al. (2022) reproduction: "A Unified Neural Network Model for
Readability Assessment with Feature Projection and Length-Balanced Loss".

Pipeline
--------
1. Extract handcrafted linguistic features for every text (standardised
   on the training split).
2. Compute a per-training-sample length-balanced weight from (length_bin,
   class) joint counts, to de-bias the length <-> class shortcut.
3. Fine-tune a BERT + feature-projection model with the length-balanced
   cross-entropy.  The feature vector is projected onto the orthogonal
   complement of the BERT representation so the two branches carry
   complementary information; their concatenation feeds a linear head.

Reports Accuracy / macro Pre / Rec / F1 / QWK.  Three seeds: 13 / 42 / 2024.

Example
-------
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
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from dataset import (
    Li2022Dataset, build_label_map, collate, find_label, find_text,
    load_jsonl, load_metadata,
)
from features import extract_matrix, feature_names
from loss import LengthBalancedCE, compute_length_balanced_weights
from metrics import compute_metrics, format_metrics
from model import Li2022Model


MODEL_BY_LANG = {
    "en": "bert-base-uncased",
    "zh": "/home/wang/item/Lee_2021/bert-base-chinese",
}

# Per-dataset defaults (Li 2022 Appendix A).
DATASET_CONFIG: Dict[str, Dict[str, Any]] = {
    "weebit":         {"batch_size": 16, "epochs": 10, "lr": 2e-5, "num_bins": 4},
    "cambridge":      {"batch_size": 16, "epochs": 10, "lr": 2e-5, "num_bins": 4},
    "onestopenglish": {"batch_size": 16, "epochs": 10, "lr": 2e-5, "num_bins": 3},
    "cmer":           {"batch_size": 16, "epochs": 10, "lr": 2e-5, "num_bins": 4},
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
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            features=batch["features"].to(device),
        )
        preds.extend(logits.argmax(-1).cpu().tolist())
        trues.extend(batch["label"].tolist())
    return compute_metrics(trues, preds)


def _texts_labels(records, label_map):
    texts = [find_text(r) for r in records]
    labels = np.asarray(
        [label_map[find_label(r)] for r in records], dtype=np.int64,
    )
    return texts, labels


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
    ap.add_argument("--num_bins", type=int, default=None,
                    help="Number of length bins for length-balanced loss.")
    ap.add_argument("--disable_lb", action="store_true",
                    help="Ablation: disable length-balanced loss (uniform).")
    ap.add_argument("--disable_fp", action="store_true",
                    help="Ablation: disable feature projection (naive cat).")
    ap.add_argument("--output_dir", default="../outputs_li2022")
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
    epochs = args.epochs or cfg.get("epochs", 10)
    lr = args.lr or cfg.get("lr", 2e-5)
    num_bins = args.num_bins or cfg.get("num_bins", 4)
    model_name = args.model_name or MODEL_BY_LANG[language]

    print(f"[Li2022/{name}/seed={args.seed}] lang={language}  "
          f"model={model_name}  epochs={epochs}  bs={batch_size}  lr={lr}  "
          f"num_bins={num_bins}  "
          f"LB={'off' if args.disable_lb else 'on'}  "
          f"FP={'off' if args.disable_fp else 'on'}")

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

    train_texts, y_train = _texts_labels(train_records, label_map)
    dev_texts, _ = _texts_labels(dev_records, label_map)
    test_texts, _ = _texts_labels(test_records, label_map)

    # ---- Step 1: handcrafted features (fit standardiser on train) ---- #
    n_feats = len(feature_names(language))
    print(f"  >> Step 1: extracting {n_feats} handcrafted features per text ...")
    feat_train = extract_matrix(train_texts, language)
    feat_dev = extract_matrix(dev_texts, language)
    feat_test = extract_matrix(test_texts, language)
    mu = feat_train.mean(axis=0)
    sd = feat_train.std(axis=0) + 1e-6
    feat_train = (feat_train - mu) / sd
    feat_dev = (feat_dev - mu) / sd
    feat_test = (feat_test - mu) / sd

    # ---- Step 2: length-balanced sample weights ---- #
    train_lengths = [len(t) for t in train_texts]
    if args.disable_lb:
        lb_w = np.ones(len(train_texts), dtype=np.float32)
        lb_edges = []
        print("  >> Step 2: length-balanced loss DISABLED (uniform weights)")
    else:
        lb_w, lb_edges = compute_length_balanced_weights(
            train_lengths, y_train, num_labels, num_bins,
        )
        print(f"  >> Step 2: length-bin edges = "
              f"{[int(x) for x in lb_edges]}  "
              f"weight range=[{lb_w.min():.3f}, {lb_w.max():.3f}]  "
              f"mean={lb_w.mean():.3f}")

    # ---- Step 3: tokenise + datasets ---- #
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    ds_train = Li2022Dataset(train_records, feat_train, tokenizer,
                             label_map, max_len=args.max_len)
    ds_dev = Li2022Dataset(dev_records, feat_dev, tokenizer,
                           label_map, max_len=args.max_len)
    ds_test = Li2022Dataset(test_records, feat_test, tokenizer,
                            label_map, max_len=args.max_len)
    train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                              collate_fn=collate, num_workers=args.num_workers)
    dev_loader = DataLoader(ds_dev, batch_size=batch_size, shuffle=False,
                            collate_fn=collate, num_workers=args.num_workers)
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False,
                             collate_fn=collate, num_workers=args.num_workers)

    # ---- Step 4: model / optimiser / scheduler ---- #
    model = Li2022Model(
        model_name=model_name,
        num_labels=num_labels,
        n_features=n_feats,
        use_projection=not args.disable_fp,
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

    criterion = LengthBalancedCE(lb_w).to(device)

    # ---- Step 5: training loop with best-dev-F1 checkpointing ---- #
    best_f1 = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in train_loader:
            labels = batch["label"].to(device)
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                features=batch["features"].to(device),
            )
            loss = criterion(logits, labels, batch["idx"].to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            bs = labels.size(0)
            tot += loss.item() * bs
            n += bs
        dev_m = evaluate(model, dev_loader, device)
        print(f"    [Ep {ep:02d}] train_loss={tot / max(n, 1):.4f}  "
              f"dev: {format_metrics(dev_m)}")
        if dev_m["f1"] > best_f1:
            best_f1 = dev_m["f1"]
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    test_m = evaluate(model, test_loader, device)
    print(f"[Li2022/{name}/seed={args.seed}] TEST : {format_metrics(test_m)}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{name}_seed{args.seed}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "li2022-unified",
            "dataset": name,
            "language": language,
            "seed": args.seed,
            "model_name": model_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "num_bins": num_bins,
            "disable_lb": bool(args.disable_lb),
            "disable_fp": bool(args.disable_fp),
            "n_features": int(n_feats),
            "length_bin_edges": [float(x) for x in lb_edges],
            "best_dev_f1": best_f1,
            "test": test_m,
        }, f, indent=2, ensure_ascii=False)
    print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
