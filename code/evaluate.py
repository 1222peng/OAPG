import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from common import DATASETS
from utils.degree import decode


def scores(gold, predicted, grades):
    n = len(gold)
    actual = Counter(gold)
    assigned = Counter(predicted)
    pairs = list(zip(gold, predicted, strict=True))
    hits = Counter(y for y, p in pairs if y == p)
    accuracy = sum(hits.values()) / n
    precision = sum(s * hits[g] / assigned[g] for g, s in actual.items() if assigned[g]) / n
    f1 = sum(s * 2 * hits[g] / (s + assigned[g]) for g, s in actual.items()) / n

    levels = range(1, grades + 1)
    observed = sum((y - p) ** 2 for y, p in pairs)
    expected = sum((y - p) ** 2 * actual[y] * assigned[p] for y in levels for p in levels)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": accuracy,
        "f1": f1,
        "qwk": 1 - n * observed / expected if expected else None,
    }


def read_run(path):
    path = Path(path)
    if path.is_dir():
        path /= "predictions.json"
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise TypeError(f"{path}: expected a prediction object.")
    dataset, grades = data.get("dataset"), data.get("grades")
    digest, seed = data.get("input_sha256"), data.get("seed")
    if (
        not isinstance(dataset, str)
        or dataset not in DATASETS
        or type(grades) is not int
        or grades != DATASETS[dataset]["grades"]
    ):
        raise ValueError(f"{path}: invalid dataset or grade count.")
    if not isinstance(digest, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", digest):
        raise ValueError(f"{path}: invalid input_sha256.")
    if "seed" not in data or (seed is not None and type(seed) is not int):
        raise ValueError(f"{path}: expected an integer seed or null.")
    rows = data.get("predictions")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty predictions array.")
    labels, predicted = {}, []
    for i, row in enumerate(rows, 1):
        location = f"{path}, row {i}"
        if not isinstance(row, dict) or type(row.get("id")) is not int or row["id"] in labels:
            raise ValueError(f"{location}: expected a unique integer id.")
        label, final = row.get("label"), row.get("final_degree")
        if type(label) is not int or not 1 <= label <= grades:
            raise ValueError(f"{location}: evaluation requires a label from 1 to {grades}.")
        raw = row.get("raw")
        if (
            not isinstance(raw, list)
            or len(raw) != grades - 1
            or any(v not in ("Yes", "No") for v in raw)
        ):
            raise ValueError(f"{location}: expected {grades - 1} binary decisions.")
        corrected, degree = decode(raw)
        if type(final) is not int or final != degree or row.get("corrected") != corrected:
            raise ValueError(f"{location}: inconsistent corrected decisions or final_degree.")
        labels[row["id"]] = label
        predicted.append(final)
    return (dataset, digest.lower(), labels), seed, scores(labels.values(), predicted, grades)


def evaluate(path):
    return read_run(path)[2]


def summarize(paths):
    if not paths:
        raise ValueError("Provide at least one run.")
    runs, seeds = [], set()
    for path in paths:
        identity, seed, result = read_run(path)
        if not runs:
            reference = identity
        elif identity != reference:
            raise ValueError(f"{path}: dataset, input hash, sample ids or labels differ.")
        if len(paths) > 1 and (seed is None or seed in seeds):
            raise ValueError("Multiple runs require distinct, non-null training seeds.")
        seeds.add(seed)
        runs.append({"seed": seed, **result})
    dataset, _, labels = reference
    report = {"dataset": dataset, "count": len(labels), "runs": runs}
    if len(runs) > 1:
        for name, aggregate in (("mean", mean), ("std", stdev)):
            report[name] = {}
            for key in result:
                values = [run[key] for run in runs]
                report[name][key] = aggregate(values) if None not in values else None
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        nargs="+",
        default=[Path("outputs")],
        help="One directory per training seed, each containing predictions.json.",
    )
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.input_dir), indent=2, allow_nan=False))
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
