#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="$ROOT_DIR/.venv-experiment/bin/python"
MLX_LORA="$ROOT_DIR/.venv-experiment/bin/mlx_lm.lora"
MODEL="mlx-community/Qwen2.5-0.5B-Instruct-4bit"

export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=600

cd "$ROOT_DIR"
mkdir -p experiments/checkpoints experiments/results experiments/runs

"$PYTHON" experiments/prepare_data.py
"$PYTHON" experiments/evaluate.py --variant base --step 0 --output experiments/results/eval_base_step_000.json

for VARIANT in sequential parallel; do
  if [[ "$VARIANT" == "sequential" ]]; then
    LABEL="sequential_sft"
  else
    LABEL="parallel_sft"
  fi
  ADAPTER_DIR="experiments/checkpoints/$LABEL"
  DATA_DIR="experiments/cache/data_$VARIANT"
  LOG_FILE="experiments/runs/train_$LABEL.log"

  "$MLX_LORA" \
    --model "$MODEL" \
    --train \
    --mask-prompt \
    --data "$DATA_DIR" \
    --adapter-path "$ADAPTER_DIR" \
    --iters 80 \
    --batch-size 1 \
    --grad-accumulation-steps 4 \
    --learning-rate 0.0001 \
    --num-layers 8 \
    --max-seq-length 768 \
    --steps-per-report 5 \
    --steps-per-eval 20 \
    --save-every 20 \
    --val-batches 8 \
    --seed 42 2>&1 | tee "$LOG_FILE"

  "$PYTHON" experiments/parse_training_logs.py \
    --variant "$LABEL" \
    --log "$LOG_FILE" \
    --output "experiments/results/training_$LABEL.json"

  for STEP in 20 40 60 80; do
    CHECKPOINT=$(printf "%s/%07d_adapters.safetensors" "$ADAPTER_DIR" "$STEP")
    "$PYTHON" experiments/evaluate.py \
      --variant "$LABEL" \
      --step "$STEP" \
      --adapter-dir "$ADAPTER_DIR" \
      --checkpoint "$CHECKPOINT" \
      --output "$(printf "experiments/results/eval_%s_step_%03d.json" "$LABEL" "$STEP")"
  done
done

"$PYTHON" experiments/aggregate_results.py
