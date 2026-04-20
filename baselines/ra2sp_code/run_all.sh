#!/usr/bin/env bash
# RA2SP on all 4 datasets x 3 seeds.
#
# Usage:
#   bash run_all.sh              # default: GPU 0
#   bash run_all.sh 1            # use GPU 1
#   GPU=2 bash run_all.sh        # or via env var
set -euo pipefail

cd "$(dirname "$0")"

GPU="${1:-${GPU:-0}}"
SEEDS=(13 42 2024)
DATASETS=(weebit cambridge onestopenglish cmer)
DATA_ROOT="${DATA_ROOT:-../processed_data}"
OUTPUT_DIR="${OUTPUT_DIR:-../outputs_ra2sp}"

mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/logs"

for ds in "${DATASETS[@]}"; do
  for sd in "${SEEDS[@]}"; do
    echo "============================================================"
    echo ">>> [RA2SP] dataset=$ds   seed=$sd   gpu=$GPU"
    echo "============================================================"
    python train.py \
      --data_dir "$DATA_ROOT/$ds" \
      --seed "$sd" \
      --gpu "$GPU" \
      --output_dir "$OUTPUT_DIR" \
      2>&1 | tee "$OUTPUT_DIR/logs/${ds}_seed${sd}.log"
  done
done

echo "============================================================"
echo ">>> [RA2SP] Aggregating results (mean \u00b1 std across 3 seeds)"
echo "============================================================"
python aggregate.py --output_dir "$OUTPUT_DIR"
