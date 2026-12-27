import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

METRICS = ("acc", "pre", "rec", "f1", "qwk")


def summarize(directory):
    groups = defaultdict(dict)
    for path in sorted(directory.glob("*_seed*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        name = record["dataset"]
        seed = record["seed"]
        runs = groups[name]
        if seed in runs:
            raise ValueError(f"{path} repeats seed {seed} for {name}.")
        if runs:
            first = next(iter(runs.values()))
            for field in (
                "model",
                "model_name",
                "split_sha256",
                "secondary",
                "soft_kind",
                "disable_fp",
                "disable_lb",
                "lr",
                "epochs",
                "batch_size",
                "num_bins",
                "num_segments",
                "alpha",
                "sigma",
                "tau",
                "pretrain_epochs",
                "beta",
                "temperature",
            ):
                if record.get(field) != first.get(field):
                    raise ValueError(f"{path} differs in {field} for {name}.")
        runs[seed] = record
    if not groups:
        raise ValueError(f"No result files in {directory}.")
    for name, runs in groups.items():
        for field in ("test", "bert_only_test"):
            if field not in next(iter(runs.values())):
                continue
            label = name if field == "test" else f"{name}/bert-only"
            row = [label, str(len(runs))]
            for metric in METRICS:
                values = [rec[field][metric] for rec in runs.values()]
                if None in values:
                    row.append("NA")
                    continue
                if not all(math.isfinite(x) for x in values):
                    raise ValueError(f"Invalid {metric} for {name}.")
                value = f"{100 * mean(values):.2f}"
                if len(values) > 1:
                    value += f" ± {100 * stdev(values):.2f}"
                row.append(value)
            yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        rows = list(summarize(args.output_dir))
    except (KeyError, ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    print("\t".join(["Dataset", "Seeds", *(key.upper() for key in METRICS)]))
    for row in rows:
        print("\t".join(row))


if __name__ == "__main__":
    main()
