"""Fine-tune BERT as the "initial predictor" and dump its soft-label
probabilities on train / dev / test, following Lee et al. (2021).

The subsequent non-neural secondary predictor in ``train.py`` consumes
these probabilities together with the handcrafted feature matrix.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from dataset import BertClsDataset, collate


def _train_epoch(model, loader, device, optimizer, scheduler) -> float:
    model.train()
    total = 0.0
    n = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items() if k != "idx"}
        labels = batch.pop("label")
        out = model(**batch, labels=labels)
        optimizer.zero_grad()
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        bs = labels.size(0)
        total += out.loss.item() * bs
        n += bs
    return total / max(n, 1)


@torch.no_grad()
def _predict_probs(model, loader, device, num_labels: int) -> Tuple[np.ndarray, List[int], List[int]]:
    model.eval()
    probs = np.zeros((len(loader.dataset), num_labels), dtype=np.float32)
    preds: List[int] = [0] * len(loader.dataset)
    trues: List[int] = [0] * len(loader.dataset)
    for batch in loader:
        idx = batch["idx"].tolist()
        labels = batch["label"].tolist()
        inp = {k: v.to(device) for k, v in batch.items() if k not in ("idx", "label")}
        logits = model(**inp).logits
        p = torch.softmax(logits, dim=-1).cpu().numpy()
        for j, i in enumerate(idx):
            probs[i] = p[j]
            preds[i] = int(p[j].argmax())
            trues[i] = labels[j]
    return probs, preds, trues


def train_bert_and_get_softlabels(
    model_name: str,
    num_labels: int,
    records_train,
    records_dev,
    records_test,
    label_map: Dict,
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_len: int = 512,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    num_workers: int = 0,
) -> Dict[str, np.ndarray]:
    """Fine-tune BERT then return soft-label probabilities for all splits."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    ds_train = BertClsDataset(records_train, tokenizer, label_map, max_len=max_len)
    ds_dev = BertClsDataset(records_dev, tokenizer, label_map, max_len=max_len)
    ds_test = BertClsDataset(records_test, tokenizer, label_map, max_len=max_len)

    train_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, collate_fn=collate)
    dev_loader = DataLoader(ds_dev, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, collate_fn=collate)
    test_loader = DataLoader(ds_test, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, collate_fn=collate)
    # For getting soft labels on the training split (for the secondary model)
    # we turn off shuffling so the returned array lines up with records_train.
    train_infer_loader = DataLoader(ds_train, batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, collate_fn=collate)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    ).to(device)

    no_decay = ("bias", "LayerNorm.weight")
    grouped = [
        {"params": [p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay)], "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(grouped, lr=lr)
    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * warmup_ratio),
        num_training_steps=total_steps,
    )

    for epoch in range(1, epochs + 1):
        loss = _train_epoch(model, train_loader, device, optimizer, scheduler)
        # cheap dev accuracy estimate
        _, dev_pred, dev_true = _predict_probs(model, dev_loader, device, num_labels)
        acc = float(np.mean(np.asarray(dev_pred) == np.asarray(dev_true)))
        print(f"    [BERT] epoch {epoch:02d}  train_loss={loss:.4f}  dev_acc={acc*100:.2f}")

    probs_train, _, _ = _predict_probs(model, train_infer_loader, device, num_labels)
    probs_dev, _, _ = _predict_probs(model, dev_loader, device, num_labels)
    probs_test, bert_test_pred, _ = _predict_probs(model, test_loader, device, num_labels)
    return {
        "probs_train": probs_train,
        "probs_dev": probs_dev,
        "probs_test": probs_test,
        "bert_test_pred": np.asarray(bert_test_pred, dtype=np.int64),
    }
