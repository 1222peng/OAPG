"""Aggregate per-seed test results into a mean/std table across 3 seeds."""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from statistics import mean, pstdev


METRIC_ORDER = ("acc", "pre", "rec", "f1", "qwk")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", default="../outputs_zeng_soft")
    args = ap.parse_args()

    buckets = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(args.output_dir, "*_seed*.json"))):
        with open(path, "r", encoding="utf-8") as f:
            rec = json.load(f)
        buckets[rec["dataset"]].append(rec)

    if not buckets:
        print(f"No result files found in {args.output_dir}")
        return

    header = ["dataset", "n_seeds"] + [m.upper() for m in METRIC_ORDER]
    print("  ".join(f"{h:>14}" for h in header))
    for name, recs in buckets.items():
        row = [name, str(len(recs))]
        for m in METRIC_ORDER:
            vals = [r["test"][m] * 100 for r in recs]
            mu = mean(vals)
            sd = pstdev(vals) if len(vals) > 1 else 0.0
            row.append(f"{mu:.2f}\u00b1{sd:.2f}")
        print("  ".join(f"{c:>14}" for c in row))


if __name__ == "__main__":
    main()
