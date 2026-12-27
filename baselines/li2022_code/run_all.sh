set -euo pipefail

cd "$(dirname "$0")"

GPU="${1:-${GPU:-0}}"
ABL="${2:-${ABL:-full}}"
SEEDS=(13 42 2024)
model_args=()
if [[ -n "${MODEL_NAME:-}" ]]; then
  model_args+=(--model_name "$MODEL_NAME")
fi
read -r -a datasets <<< "${DATASETS:-weebit cambridge onestopenglish cmer}"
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

mkdir -p "$OUTPUT_DIR/logs"

completed=0
for ds in "${datasets[@]}"; do
  if [[ ! -f "$DATA_ROOT/$ds/metadata.json" ]]; then
    if [[ -n "${DATASETS:-}" ]]; then
      echo "Missing dataset: $DATA_ROOT/$ds" >&2
      exit 1
    fi
    continue
  fi
  for sd in "${SEEDS[@]}"; do
    echo ">>> [Li2022] dataset=$ds   seed=$sd   gpu=$GPU   abl=$ABL"
    python train.py \
      "${model_args[@]}" \
      --data_dir "$DATA_ROOT/$ds" \
      --seed "$sd" \
      --gpu "$GPU" \
      --output_dir "$OUTPUT_DIR" \
      "${EXTRA[@]}" \
      2>&1 | tee "$OUTPUT_DIR/logs/${ds}_seed${sd}_${ABL}.log"
  done
  completed=1
done

if [[ "$completed" == 0 ]]; then
  echo "No prepared datasets found in $DATA_ROOT" >&2
  exit 1
fi

python ../aggregate.py --output_dir "$OUTPUT_DIR"
