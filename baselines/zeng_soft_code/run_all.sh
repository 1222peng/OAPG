#!/usr/bin/env bash
# Zeng et al. soft-label ordinal-regression ARA on all 4 datasets x 3 seeds.
#
# Usage:
#   bash run_all.sh                    # GPU 0, gaussian soft labels
#   bash run_all.sh 1                  # GPU 1
#   bash run_all.sh 1 exp              # GPU 1, exp-decay soft labels
#   bash run_all.sh 1 hard             # GPU 1, one-hot CE ablation
#   GPU=2 SOFT_KIND=gaussian bash run_all.sh
set -euo pipefail

cd "$(dirname "$0")"

GPU="${1:-${GPU:-0}}"
SOFT_KIND="${2:-${SOFT_KIND:-gaussian}}"
SEEDS=(13 42 2024)
DATASETS=(weebit cambridge onestopenglish cmer)
DATA_ROOT="${DATA_ROOT:-../processed_data}"
OUTPUT_DIR="${OUTPUT_DIR:-../outputs_zeng_soft}"

mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/logs"

for ds in "${DATASETS[@]}"; do
  for sd in "${SEEDS[@]}"; do
    echo "============================================================"
    echo ">>> [Zeng-Soft] dataset=$ds   seed=$sd   gpu=$GPU   soft=$SOFT_KIND"
    echo "============================================================"
    python train.py \
      --data_dir "$DATA_ROOT/$ds" \
      --seed "$sd" \
      --gpu "$GPU" \
      --soft_kind "$SOFT_KIND" \
      --output_dir "$OUTPUT_DIR" \
      2>&1 | tee "$OUTPUT_DIR/logs/${ds}_seed${sd}.log"
  done
done

echo "============================================================"
echo ">>> [Zeng-Soft] Aggregating results (mean \u00b1 std across 3 seeds)"
echo "============================================================"
python aggregate.py --output_dir "$OUTPUT_DIR"
