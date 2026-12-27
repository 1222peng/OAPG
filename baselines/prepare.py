import argparse
import hashlib
import json
from pathlib import Path

DATASETS = {
    "onestopenglish": ("en", 3),
    "weebit": ("en", 5),
    "cambridge": ("en", 5),
    "cmer": ("zh", 12),
}
PARTS = {"train": "train", "validation": "dev", "test": "test"}


def convert(dataset, input_dir, output_root):
    language, levels = DATASETS[dataset]
    labels = list(range(1, levels + 1))
    result = {}
    sources = {}
    passages = {}
    for partition, name in PARTS.items():
        path = input_dir / f"{partition}.json"
        rows = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{path} must contain a nonempty array of passages.")
        for number, row in enumerate(rows, 1):
            location = f"{path}, row {number}"
            if not isinstance(row, dict):
                raise TypeError(f"{location} must be an object.")
            text, label = row.get("text"), row.get("label")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{location} requires a nonempty text field.")
            if type(label) is not int or label not in labels:
                raise ValueError(f"{location} requires a label from 1 to {levels}.")
            key = " ".join(text.casefold().split())
            if passages.setdefault(key, name) != name:
                raise ValueError(f"{location} duplicates a passage in another partition.")
            if dataset == "onestopenglish":
                source = row.get("source_id")
                if type(source) not in (int, str) or not str(source).strip():
                    raise ValueError(f"{location} requires a source_id.")
                if text.strip().splitlines()[0].strip().casefold() in {
                    "elementary",
                    "intermediate",
                    "advanced",
                }:
                    raise ValueError(f"{location} still contains a reading-level header.")
                group, grades = sources.setdefault(str(source).strip(), (name, []))
                if group != name:
                    raise ValueError(f"{location} shares a source with another partition.")
                grades.append(label)
        result[name] = rows
    if any(sorted(grades) != labels for _, grades in sources.values()):
        raise ValueError("Each OneStopEnglish source needs one passage per reading level.")
    if {row["label"] for row in result["train"]} != set(labels):
        raise ValueError("The training partition must contain every reading level.")
    metadata = {
        "dataset": dataset,
        "language": language,
        "labels": labels,
        "split_sha256": hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest(),
    }
    dest = output_root / dataset
    dest.mkdir(parents=True, exist_ok=False)
    for name, rows in result.items():
        with (dest / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} passages")
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=[*DATASETS, "onestope"], required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("processed_data"))
    args = parser.parse_args()
    dataset = "onestopenglish" if args.dataset == "onestope" else args.dataset
    try:
        convert(dataset, args.input_dir, args.output_root)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
