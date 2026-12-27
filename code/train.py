import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from common import CUTOFF, DATASETS, STUDENT, onestope_passage, write_json
from qwen import encode_example, load_tokenizer

from data import load_traces


def recipe(dataset, size, seed):
    spec = DATASETS[dataset]
    return {
        "stage": "sft",
        "do_train": True,
        "template": "qwen",
        "finetuning_type": "lora",
        "lora_target": "all",
        "lora_rank": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "cutoff_len": CUTOFF,
        "train_on_prompt": False,
        "packing": False,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "optim": "adamw_torch",
        "lr_scheduler_type": "cosine",
        "max_grad_norm": 1.0,
        "bf16": True,
        "learning_rate": spec["lr"],
        "num_train_epochs": spec["epochs"],
        "warmup_ratio": 0.05,
        "warmup_steps": spec["warmup_steps"] if size == spec["train_size"] else 0,
        "seed": seed,
        "data_seed": seed,
        "save_strategy": "no",
        "report_to": "none",
        "logging_steps": 10,
        "overwrite_cache": True,
    }


def train_all(traces, output, model=STUDENT, seed=42, *, cpu=False):
    from llamafactory.train.tuner import run_exp

    meta = json.loads((traces / "train.json").read_text(encoding="utf-8"))
    dataset, rows = meta["dataset"], meta["items"]
    grades = DATASETS[dataset]["grades"]
    if not rows:
        raise ValueError("Empty training set.")
    if dataset == "onestope" and any(
        onestope_passage(row["text"], row["label"]) != row["text"] for row in rows
    ):
        raise ValueError("OneStopEnglish level headers detected. Regenerate the teacher traces.")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory for each training run.")
    targets = {g: load_traces(traces / f"boundary_{g}.jsonl", rows, g) for g in range(1, grades)}
    tokenizer = load_tokenizer(model)
    params = recipe(dataset, len(rows), seed)
    if cpu:
        params.update(bf16=False, use_cpu=True)
    output.mkdir(parents=True, exist_ok=True)
    for g, answers in targets.items():
        with TemporaryDirectory(prefix="oapg_") as tmp:
            name = f"boundary_{g}"
            records = []
            for i, (row, target) in enumerate(zip(rows, answers, strict=True), 1):
                try:
                    prompt, _ = encode_example(tokenizer, row["text"], g, target)
                except ValueError as exc:
                    raise ValueError(f"Row {i}: {exc}") from exc
                records.append({"instruction": prompt, "input": "", "output": target})
            write_json(Path(tmp) / "dataset_info.json", {name: {"file_name": "train.json"}})
            write_json(Path(tmp) / "train.json", records)
            dest = output / name
            run_exp(
                dict(
                    params,
                    model_name_or_path=model,
                    dataset_dir=tmp,
                    dataset=name,
                    output_dir=str(dest.resolve()),
                )
            )
            if not (dest / "adapter_model.safetensors").is_file():
                raise RuntimeError(f"No LoRA weights in {dest}")
            gc.collect()

    write_json(
        output / "run.json",
        {
            "dataset": dataset,
            "seed": seed,
            "model": model,
            "teacher": meta["teacher"],
            "train_count": len(rows),
            "training": params,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=STUDENT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Train on CPU in FP32.")
    args = parser.parse_args()
    train_all(args.traces_dir, args.output_dir, args.model, args.seed, cpu=args.cpu)


if __name__ == "__main__":
    main()
