"""Lee et al. (2021) hybrid RA pipeline.

Pipeline (Fig. 2 of the paper):
  1) Fine-tune BERT as the "initial predictor" to obtain soft-label
     probabilities for train / dev / test.
  2) Extract handcrafted linguistic features for every text.
  3) Train a non-neural secondary predictor (default: RandomForest, the
     paper's best "RF-T1" variant) on [soft_labels | features] and
     evaluate on the test set.

Reports Accuracy / macro Pre / macro Rec / macro F1 / QWK (same as the
other reproductions in this repo). Three seeds: 13 / 42 / 2024.

Example:
    python train.py --data_dir ../processed_data/cambridge --seed 42 --gpu 0
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Any, Dict, List

import numpy as np
import torch

from bert_encoder import train_bert_and_get_softlabels
from dataset import build_label_map, find_label, load_jsonl, load_metadata
from features import extract_matrix, feature_names
from metrics import compute_metrics, format_metrics


# Language -> model routing (same as the other reproductions).
MODEL_BY_LANG = {
    "en": "bert-base-uncased",
    "zh": "/home/wang/item/Lee_2021/bert-base-chinese",
}

# Reasonable defaults following Lee et al. (2021) Appendix F.
DATASET_CONFIG: Dict[str, Dict[str, Any]] = {
    "weebit":         {"batch_size": 16, "epochs": 3, "lr": 2e-5},
    "cambridge":      {"batch_size": 16, "epochs": 3, "lr": 2e-5},
    "onestopenglish": {"batch_size": 16, "epochs": 3, "lr": 2e-5},
    "cmer":           {"batch_size": 16, "epochs": 3, "lr": 2e-5},
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_secondary(kind: str, seed: int, num_labels: int):
    kind = kind.lower()
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=500, max_depth=None, min_samples_split=2,
            random_state=seed, n_jobs=-1,
        )
    if kind == "svm":
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", probability=False, random_state=seed)),
        ])
    if kind == "logr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=seed)),
        ])
    if kind == "xgb":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("xgboost not installed. pip install xgboost") from exc
        return XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.1,
            objective="multi:softprob", num_class=num_labels,
            random_state=seed, n_jobs=-1, tree_method="hist",
        )
    raise ValueError(f"Unknown secondary model: {kind}")


def _records_to_arrays(records, label_map):
    texts = [r["text"] for r in records]
    labels = np.asarray([label_map[find_label(r)] for r in records], dtype=np.int64)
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
    ap.add_argument("--secondary", default="rf", choices=["rf", "svm", "logr", "xgb"],
                    help="Non-neural secondary predictor (Lee2021 default = rf).")
    ap.add_argument("--output_dir", default="../outputs_lee2021")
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
    epochs = args.epochs or cfg.get("epochs", 3)
    lr = args.lr or cfg.get("lr", 2e-5)
    model_name = args.model_name or MODEL_BY_LANG[language]
    print(f"[Lee2021/{name}/seed={args.seed}] lang={language}  model={model_name}  "
          f"epochs={epochs}  bs={batch_size}  lr={lr}  secondary={args.secondary}")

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

    train_texts, y_train = _records_to_arrays(train_records, label_map)
    dev_texts, y_dev = _records_to_arrays(dev_records, label_map)
    test_texts, y_test = _records_to_arrays(test_records, label_map)

    # -------- Step 1: BERT soft labels -------- #
    print("  >> Step 1: fine-tuning BERT and extracting soft labels ...")
    bert = train_bert_and_get_softlabels(
        model_name=model_name,
        num_labels=num_labels,
        records_train=train_records,
        records_dev=dev_records,
        records_test=test_records,
        label_map=label_map,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        max_len=args.max_len,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        num_workers=args.num_workers,
    )
    bert_only_metrics = compute_metrics(y_test.tolist(), bert["bert_test_pred"].tolist())

    # -------- Step 2: handcrafted features -------- #
    print(f"  >> Step 2: extracting handcrafted features ({len(feature_names(language))} per text) ...")
    feat_train = extract_matrix(train_texts, language)
    feat_dev = extract_matrix(dev_texts, language)
    feat_test = extract_matrix(test_texts, language)

    # -------- Step 3: train secondary predictor on [softlabels | features] -------- #
    print(f"  >> Step 3: training secondary model = {args.secondary} on [soft_labels | features] ...")
    X_train = np.concatenate([bert["probs_train"], feat_train], axis=1)
    X_test = np.concatenate([bert["probs_test"], feat_test], axis=1)
    clf = build_secondary(args.secondary, args.seed, num_labels)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    hybrid_metrics = compute_metrics(y_test.tolist(), y_pred.tolist())
    print(f"[Lee2021/{name}/seed={args.seed}] BERT-only : {format_metrics(bert_only_metrics)}")
    print(f"[Lee2021/{name}/seed={args.seed}] HYBRID    : {format_metrics(hybrid_metrics)}")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, f"{name}_seed{args.seed}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "model": "lee2021-hybrid",
            "dataset": name,
            "language": language,
            "seed": args.seed,
            "model_name": model_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "secondary": args.secondary,
            "n_features": int(feat_train.shape[1]),
            "bert_only_test": bert_only_metrics,
            "test": hybrid_metrics,
        }, f, indent=2, ensure_ascii=False)
    print(f"  saved -> {out_path}")


if __name__ == "__main__":
    main()
