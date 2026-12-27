set -euo pipefail

cd "$(dirname "$0")"

GPU="${1:-${GPU:-0}}"
SOFT_KIND="${2:-${SOFT_KIND:-gaussian}}"
SEEDS=(13 42 2024)
model_args=()
if [[ -n "${MODEL_NAME:-}" ]]; then
  model_args+=(--model_name "$MODEL_NAME")
fi
read -r -a datasets <<< "${DATASETS:-weebit cambridge onestopenglish cmer}"
DATA_ROOT="${DATA_ROOT:-../processed_data}"
OUTPUT_DIR="${OUTPUT_DIR:-../outputs_zeng_soft}"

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
    echo ">>> [Zeng-Soft] dataset=$ds   seed=$sd   gpu=$GPU   soft=$SOFT_KIND"
    python train.py \
      "${model_args[@]}" \
      --data_dir "$DATA_ROOT/$ds" \
      --seed "$sd" \
      --gpu "$GPU" \
      --soft_kind "$SOFT_KIND" \
      --output_dir "$OUTPUT_DIR" \
      2>&1 | tee "$OUTPUT_DIR/logs/${ds}_seed${sd}.log"
  done
  completed=1
done

if [[ "$completed" == 0 ]]; then
  echo "No prepared datasets found in $DATA_ROOT" >&2
  exit 1
fi

python ../aggregate.py --output_dir "$OUTPUT_DIR"
