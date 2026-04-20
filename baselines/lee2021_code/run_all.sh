#!/usr/bin/env bash
# Lee et al. (2021) hybrid model on all 4 datasets x 3 seeds.
#
# Usage:
#   bash run_all.sh                   # default: GPU 0, secondary=rf
#   bash run_all.sh 1                 # use GPU 1
#   bash run_all.sh 1 svm             # GPU 1, secondary=svm
#   GPU=2 SECONDARY=xgb bash run_all.sh
set -euo pipefail

cd "$(dirname "$0")"

GPU="${1:-${GPU:-0}}"
SECONDARY="${2:-${SECONDARY:-rf}}"
SEEDS=(13 42 2024)
DATASETS=(weebit cambridge onestopenglish cmer)
DATA_ROOT="${DATA_ROOT:-../processed_data}"
OUTPUT_DIR="${OUTPUT_DIR:-../outputs_lee2021}"

mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/logs"

for ds in "${DATASETS[@]}"; do
  for sd in "${SEEDS[@]}"; do
    echo "============================================================"
    echo ">>> [Lee2021] dataset=$ds   seed=$sd   gpu=$GPU   secondary=$SECONDARY"
    echo "============================================================"
    python train.py \
      --data_dir "$DATA_ROOT/$ds" \
      --seed "$sd" \
      --gpu "$GPU" \
      --secondary "$SECONDARY" \
      --output_dir "$OUTPUT_DIR" \
      2>&1 | tee "$OUTPUT_DIR/logs/${ds}_seed${sd}.log"
  done
done

echo "============================================================"
echo ">>> [Lee2021] Aggregating results (mean \u00b1 std across 3 seeds)"
echo "============================================================"
python aggregate.py --output_dir "$OUTPUT_DIR"
