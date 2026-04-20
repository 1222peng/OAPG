#!/usr/bin/env bash
# Li et al. (2022) unified BERT + feature-projection + length-balanced loss
# on all 4 datasets x 3 seeds.
#
# Usage:
#   bash run_all.sh                   # default: GPU 0, full model
#   bash run_all.sh 1                 # use GPU 1
#   bash run_all.sh 1 no_lb           # GPU 1, ablate length-balanced loss
#   bash run_all.sh 1 no_fp           # GPU 1, ablate feature projection
#   bash run_all.sh 1 no_lb_no_fp     # GPU 1, ablate both (naive cat + CE)
#   GPU=2 ABL=no_lb bash run_all.sh
set -euo pipefail

cd "$(dirname "$0")"

GPU="${1:-${GPU:-0}}"
ABL="${2:-${ABL:-full}}"
SEEDS=(13 42 2024)
DATASETS=(weebit cambridge onestopenglish cmer)
DATA_ROOT="${DATA_ROOT:-../processed_data}"
OUTPUT_DIR="${OUTPUT_DIR:-../outputs_li2022}"

EXTRA=()
case "$ABL" in
  full)         : ;;
  no_lb)        EXTRA+=(--disable_lb) ;;
  no_fp)        EXTRA+=(--disable_fp) ;;
  no_lb_no_fp)  EXTRA+=(--disable_lb --disable_fp) ;;
  *) echo "unknown ABL=$ABL (expected: full | no_lb | no_fp | no_lb_no_fp)" >&2; exit 1 ;;
esac

mkdir -p "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR/logs"

for ds in "${DATASETS[@]}"; do
  for sd in "${SEEDS[@]}"; do
    echo "============================================================"
    echo ">>> [Li2022] dataset=$ds   seed=$sd   gpu=$GPU   abl=$ABL"
    echo "============================================================"
    python train.py \
      --data_dir "$DATA_ROOT/$ds" \
      --seed "$sd" \
      --gpu "$GPU" \
      --output_dir "$OUTPUT_DIR" \
      "${EXTRA[@]}" \
      2>&1 | tee "$OUTPUT_DIR/logs/${ds}_seed${sd}_${ABL}.log"
  done
done

echo "============================================================"
echo ">>> [Li2022] Aggregating results (mean \u00b1 std across 3 seeds)"
echo "============================================================"
python aggregate.py --output_dir "$OUTPUT_DIR"
