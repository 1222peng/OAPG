import argparse
import hashlib
import json
from pathlib import Path

from common import DATASETS, MAX_NEW_TOKENS, STUDENT, SYSTEM, read_items, write_json
from qwen import LocalExperts, encode_example, load_tokenizer
from utils.degree import chat, decode, parse_answer


def remote_experts(path, grades, student_tokenizer=STUDENT):
    servers = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(servers, list) or len(servers) != grades - 1:
        raise ValueError(f"Provide exactly {grades - 1} endpoints in ascending boundary order.")
    pairs = [(s["url"], s["model"]) for s in servers]
    if len(set(pairs)) != len(pairs):
        raise ValueError("Each boundary needs its own URL/model combination.")
    tokenizer = load_tokenizer(student_tokenizer)

    def ask(text, g):
        url, model = pairs[g - 1]
        prompt, _ = encode_example(tokenizer, text, g)
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
        return chat(url, model, messages, MAX_NEW_TOKENS, "OAPG_STUDENT_KEY")

    return ask


def predict(items, dataset, ask, seed=None, save_traces=False):
    grades = DATASETS[dataset]["grades"]
    predictions = []
    for i, row in enumerate(items, 1):
        answers, raw = [], []
        for g in range(1, grades):
            try:
                answer = ask(row["text"], g)
                vote = parse_answer(answer)
            except (ValueError, IndexError, TypeError, KeyError, OSError) as exc:
                raise RuntimeError(f"Invalid response for row {i}, boundary {g}: {exc}") from exc
            raw.append(vote)
            answers.append(answer)
        corrected, degree = decode(raw)
        result = {"id": i, "raw": raw, "corrected": corrected, "final_degree": degree}
        if "label" in row:
            result["label"] = row["label"]
        if save_traces:
            result["responses"] = answers
        predictions.append(result)
        if i % 10 == 0:
            print(f"Predicted {i}/{len(items)}")
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    return {
        "dataset": dataset,
        "grades": grades,
        "input_sha256": digest,
        "seed": seed,
        "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--input-file", "-i", type=Path, required=True)
    parser.add_argument("--output-dir", "-o", type=Path, default=Path("outputs"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--save-traces", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--student-tokenizer", default=STUDENT, help="Tokenizer for remote adapters."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--adapters-dir", type=Path)
    group.add_argument("--endpoints", type=Path, help="JSON array of {url, model} objects.")
    args = parser.parse_args()
    grades = DATASETS[args.dataset]["grades"]
    items = read_items(args.input_file, args.dataset, require_label=False)
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be positive.")
        items = items[: args.limit]
    path = args.output_dir / "predictions.json"
    if path.exists():
        parser.error(f"{path} already exists. Use a new output directory.")
    seed = None
    if args.adapters_dir:
        run = json.loads((args.adapters_dir / "run.json").read_text(encoding="utf-8"))
        if run["dataset"] != args.dataset:
            parser.error("Adapter and input datasets do not match.")
        seed = run["seed"]
        ask = LocalExperts(args.adapters_dir, run["model"], grades, cpu=args.cpu)
    else:
        ask = remote_experts(args.endpoints, grades, args.student_tokenizer)
    results = predict(items, args.dataset, ask, seed, args.save_traces)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(path, results)
    print(f"Saved {len(items)} predictions to {path}")


if __name__ == "__main__":
    main()
