from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any

import numpy as np
import torch
from dataset import (
    ReadabilityDataset,
    build_label_map,
    collate,
    load_jsonl,
    load_metadata,
)
from metrics import compute_metrics, format_metrics
from model import InterpretARA, supervised_contrastive_loss
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

MODEL_BY_LANG = {
    "en": "google-bert/bert-base-uncased",
    "zh": "google-bert/bert-base-chinese",
}


DATASET_CONFIG: dict[str, dict[str, Any]] = {
    "weebit": {"num_segments": 3, "alpha": 0.9, "epochs": 30, "lr": 1e-5},
    "cambridge": {"num_segments": 3, "alpha": 0.8, "epochs": 30, "lr": 1e-5},
    "onestopenglish": {"num_segments": 3, "alpha": 0.85, "epochs": 30, "lr": 1e-5},
    "cmer": {"num_segments": 4, "alpha": 0.85, "epochs": 10, "lr": 1e-5},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def run_epoch(
    model: InterpretARA,
    loader: DataLoader,
    device: torch.device,
    optimizer=None,
    scheduler=None,
    alpha: float = 0.85,
    temperature: float = 0.07,
) -> dict[str, Any]:
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_ce = 0.0
    total_cl = 0.0
    n = 0
    ys: list[int] = []
    yp: list[int] = []

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            batch = move_to_device(batch, device)
            labels = batch["label"]
            outputs = model(**batch)
            logits = outputs["logits"]
            ce = torch.nn.functional.cross_entropy(logits, labels)
            cl = supervised_contrastive_loss(outputs["doc_rep"], labels, temperature)
            loss = (1.0 - alpha) * ce + alpha * cl
            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
            bs = labels.size(0)
            total_loss += loss.item() * bs
            total_ce += ce.item() * bs
            total_cl += cl.item() * bs
            n += bs
            ys.extend(labels.detach().cpu().tolist())
            yp.extend(logits.argmax(dim=-1).detach().cpu().tolist())

    metrics = compute_metrics(ys, yp, len(loader.dataset.label_map))
    metrics.update(
        {
            "loss": total_loss / max(n, 1),
            "ce": total_ce / max(n, 1),
            "cl": total_cl / max(n, 1),
        }
    )
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--eval_batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--temperature", type=float, default=0.07)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup_ratio", type=float, default=0.1)
    ap.add_argument("--max_doc_len", type=int, default=512)
    ap.add_argument("--max_seg_len", type=int, default=256)
    ap.add_argument("--max_ling_len", type=int, default=256)
    ap.add_argument("--num_segments", type=int, default=None)
    ap.add_argument("--output_dir", default="../outputs_interpretara")
    ap.add_argument(
        "--model_name", default=None, help="Override model path. Default: language-based routing."
    )
    ap.add_argument("--num_workers", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)

    meta = load_metadata(args.data_dir)
    name = meta["dataset"]
    language = meta["language"]
    cfg = DATASET_CONFIG.get(name, {})
    epochs = args.epochs or cfg.get("epochs", 10)
    lr = args.lr or cfg.get("lr", 1e-5)
    alpha = args.alpha if args.alpha is not None else cfg.get("alpha", 0.85)
    num_segments = args.num_segments or cfg.get("num_segments", 3)

    model_name = args.model_name or MODEL_BY_LANG[language]
    print(
        f"[{name}/seed={args.seed}] language={language} model={model_name} "
        f"epochs={epochs} lr={lr} alpha={alpha} num_seg={num_segments}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_records = load_jsonl(os.path.join(args.data_dir, "train.jsonl"))
    dev_records = load_jsonl(os.path.join(args.data_dir, "dev.jsonl"))
    test_records = load_jsonl(os.path.join(args.data_dir, "test.jsonl"))

    label_map = build_label_map(meta["labels"])
    num_labels = len(label_map)

    def make_ds(records):
        return ReadabilityDataset(
            records,
            tokenizer,
            language,
            label_map,
            num_segments=num_segments,
            max_doc_len=args.max_doc_len,
            max_seg_len=args.max_seg_len,
            max_ling_len=args.max_ling_len,
        )

    train_ds = make_ds(train_records)
    dev_ds = make_ds(dev_records)
    test_ds = make_ds(test_records)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate,
        drop_last=False,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
    )

    model = InterpretARA(model_name, num_labels=num_labels).to(device)

    no_decay = ("bias", "LayerNorm.weight")
    grouped = [
        {
            "params": [
                p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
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
        tr = run_epoch(model, train_loader, device, optimizer, scheduler, alpha, args.temperature)
        dv = run_epoch(model, dev_loader, device, alpha=alpha, temperature=args.temperature)
        print(
            f"  epoch {epoch:02d}  train: {format_metrics(tr)} loss={tr['loss']:.4f}  "
            f"|  dev: {format_metrics(dv)}"
        )
        if dv["f1"] > best_dev_f1:
            best_dev_f1 = dv["f1"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    te = run_epoch(model, test_loader, device, alpha=alpha, temperature=args.temperature)
    print(f"[{name}/seed={args.seed}] BEST dev epoch={best_epoch} f1={best_dev_f1 * 100:.2f}")
    print(f"[{name}/seed={args.seed}] TEST  {format_metrics(te)}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{name}_seed{args.seed}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": "interpretara",
                "dataset": name,
                "split_sha256": meta.get("split_sha256"),
                "language": language,
                "seed": args.seed,
                "model_name": model_name,
                "batch_size": args.batch_size,
                "epochs": epochs,
                "lr": lr,
                "alpha": alpha,
                "num_segments": num_segments,
                "best_dev_epoch": best_epoch,
                "best_dev_f1": best_dev_f1,
                "test": te,
            },
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
    print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
