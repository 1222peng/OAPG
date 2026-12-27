import argparse
import json
import random
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

from common import DATASETS, read_items
from datasketch import MinHash, MinHashLSH

PAPER_SIZES = {
    "weebit": (3125, 315),
    "cambridge": (300, 30),
    "onestope": (567, 57),
    "cmer": (2260, 229),
}
JACCARD_THRESHOLD = 0.5


def _shingles(text):
    tokens = re.findall(r"[a-z0-9]+|[^\W_]", text.casefold())
    if not tokens:
        return {text}
    return {" ".join(tokens[i : i + 5]) for i in range(max(1, len(tokens) - 4))}


def _minhash_pairs(items):
    template = MinHash(num_perm=128, seed=42)
    index = MinHashLSH(num_perm=128, params=(64, 2))
    for i, item in enumerate(items):
        doc = _shingles(item["text"])
        signature = template.copy()
        signature.update_batch(token.encode("utf-8") for token in doc)
        for j in sorted(index.query(signature)):
            other = _shingles(items[j]["text"])
            if len(doc & other) / len(doc | other) > JACCARD_THRESHOLD:
                yield i, j
        index.insert(i, signature)


def check_overlap(splits):
    index = defaultdict(list)
    sizes = {}
    for part in ("test", "validation", "train"):
        for i, row in enumerate(splits[part], 1):
            doc = _shingles(row["text"])
            counts = Counter(key for token in doc for key in index.get(token, ()))
            for key, common in counts.items():
                similarity = common / (len(doc) + sizes[key] - common)
                if part != key[0] and similarity > JACCARD_THRESHOLD:
                    raise ValueError(
                        f"Jaccard > {JACCARD_THRESHOLD} between {part} row {i} and "
                        f"{key[0]} row {key[1]}."
                    )
            if part != "train":
                sizes[part, i] = len(doc)
                for token in doc:
                    index[token].append((part, i))


def _take_stratified(groups, size):
    counts = {grade: len(rows) for grade, rows in groups.items()}
    total = sum(counts.values())
    taken = dict.fromkeys(groups, 0)
    result = []
    for step in range(1, size + 1):
        available = [g for g in groups if len(groups[g]) > 1]
        if not available:
            raise ValueError("Too few distinct passages for two held-out sets.")
        grade = max(available, key=lambda g: step * counts[g] - total * taken[g])
        result.append(groups[grade].pop())
        taken[grade] += 1
    return result


def split_items(items, dataset, split_seed=42):
    rng = random.Random(split_seed)
    grades = set(range(1, DATASETS[dataset]["grades"] + 1))
    if {item["label"] for item in items} != grades:
        raise ValueError("The corpus must cover every grade for the selected dataset.")

    repeated = set()
    for i, j in _minhash_pairs(items):
        if dataset == "onestope" and items[i].get("source_id") == items[j].get("source_id"):
            continue
        repeated.update((items[i]["text"], items[j]["text"]))
    if repeated:
        warnings.warn(
            f"Keeping near-duplicate passages (token 5-gram Jaccard > {JACCARD_THRESHOLD}) and their "
            "source groups in training. Review possible label conflicts.",
            stacklevel=2,
        )

    paper_total, paper_holdout = PAPER_SIZES[dataset]
    groups = defaultdict(list)
    if dataset == "onestope":
        for item in items:
            key = item.get("source_id")
            if type(key) not in (str, int) or not str(key).strip():
                raise ValueError("OneStopE requires a nonempty source_id for each rewrite.")
            groups[str(key).strip()].append(item)
        for key, rows in groups.items():
            if len(rows) != len(grades) or {row["label"] for row in rows} != grades:
                raise ValueError(f"OneStopE source_id {key!r} needs one rewrite per grade.")
        if len(groups) < 3:
            raise ValueError("At least three OneStopE sources are needed.")
        sources, locked = [], []
        for group in groups.values():
            if any(row["text"] in repeated for row in group):
                locked.extend(group)
            else:
                sources.append(group)
        rng.shuffle(sources)
        size = (
            paper_holdout // len(grades)
            if len(items) == paper_total
            else max(1, round(len(groups) / 10))
        )
        if len(sources) < 2 * size:
            raise ValueError("Too few distinct OneStopE sources for two held-out sets.")
        test = [row for group in sources[:size] for row in group]
        validation = [row for group in sources[size : 2 * size] for row in group]
        train = locked + [row for group in sources[2 * size :] for row in group]
    else:
        locked = []
        for item in items:
            if item["text"] in repeated:
                locked.append(item)
            else:
                groups[item["label"]].append(item)
        size = paper_holdout if len(items) == paper_total else max(1, round(len(items) / 10))
        if len(items) - 2 * size < len(grades):
            raise ValueError(
                "Too few passages to keep every grade in training and two held-out sets."
            )
        for rows in groups.values():
            rng.shuffle(rows)
        test = _take_stratified(groups, size)
        validation = _take_stratified(groups, size)
        train = locked + [row for group in groups.values() for row in group]

    splits = {"train": train, "validation": validation, "test": test}
    for rows in splits.values():
        rng.shuffle(rows)
    return splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--check-overlap",
        action="store_true",
        help="Check exact cross-split token 5-gram Jaccard similarity.",
    )
    args = parser.parse_args()
    items = read_items(args.input_file, args.dataset)
    splits = split_items(items, args.dataset, args.split_seed)
    if args.check_overlap:
        check_overlap(splits)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: args.output_dir / f"{name}.json" for name in splits}
    if any(path.exists() for path in paths.values()):
        parser.error("Split files already exist. Reuse them or choose a new output directory.")
    for name, rows in splits.items():
        with paths[name].open("x", encoding="utf-8") as handle:
            json.dump(rows, handle, ensure_ascii=False, indent=2)
        print(f"{name}: {len(rows)} passages -> {paths[name]}")


if __name__ == "__main__":
    main()
