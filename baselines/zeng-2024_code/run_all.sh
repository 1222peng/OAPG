#!/usr/bin/env bash
# Run InterpretARA on all 4 datasets x 3 seeds.
# Usage:  bash run_all.sh
set -euo pipefail

cd "$(dirname "$0")"

SEEDS=(13 42 2024)
DATASETS=(weebit cambridge onestopenglish cmer)
DATA_ROOT="${DATA_ROOT:-../processed_data}"
OUTPUT_DIR="${OUTPUT_DIR:-../outputs}"

mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/logs"

for ds in "${DATASETS[@]}"; do
  for sd in "${SEEDS[@]}"; do
    echo "============================================================"
    echo ">>> dataset=$ds   seed=$sd"
    echo "============================================================"
    python train.py \
      --data_dir "$DATA_ROOT/$ds" \
      --seed "$sd" \
      --output_dir "$OUTPUT_DIR" \
      2>&1 | tee "$OUTPUT_DIR/logs/${ds}_seed${sd}.log"
  done
done

echo "============================================================"
echo ">>> Aggregating results (mean ± std across 3 seeds)"
echo "============================================================"
python aggregate.py --output_dir "$OUTPUT_DIR"
