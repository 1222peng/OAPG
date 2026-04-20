#!/usr/bin/env bash
# Plain BERT baseline on all 4 datasets x 3 seeds.
# Usage:  bash run_baseline.sh
set -euo pipefail

cd "$(dirname "$0")"

SEEDS=(13 42 2024)
DATASETS=(weebit cambridge onestopenglish cmer)
DATA_ROOT="${DATA_ROOT:-../processed_data}"
OUTPUT_DIR="${OUTPUT_DIR:-../outputs_baseline}"

mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/logs"

for ds in "${DATASETS[@]}"; do
  for sd in "${SEEDS[@]}"; do
    echo "============================================================"
    echo ">>> [BASELINE] dataset=$ds   seed=$sd"
    echo "============================================================"
    python baseline_bert.py \
      --data_dir "$DATA_ROOT/$ds" \
      --seed "$sd" \
      --output_dir "$OUTPUT_DIR" \
      2>&1 | tee "$OUTPUT_DIR/logs/${ds}_seed${sd}.log"
  done
done

echo "============================================================"
echo ">>> [BASELINE] Aggregating results (mean ± std across 3 seeds)"
echo "============================================================"
python aggregate.py --output_dir "$OUTPUT_DIR"
