#!/usr/bin/env bash
# Headline training command. One A100 80GB or H100.
#
#   bash scripts/run_train.sh
#
# Override anything via env, e.g.:
#   MODEL=Qwen/Qwen3.5-2B-Base NUM_GENERATIONS=4 bash scripts/run_train.sh

set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/env.sh

# Ensure GPU extras are installed (vllm etc). No-op if already in sync.
uv sync --extra gpu

MODEL=${MODEL:-Qwen/Qwen3.5-4B-Base}
OUTPUT_DIR=${OUTPUT_DIR:-out/qwen3p5-4b-grpo-gsm8k}
NUM_GENERATIONS=${NUM_GENERATIONS:-8}
PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE:-8}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-4}
LEARNING_RATE=${LEARNING_RATE:-1e-6}
BETA=${BETA:-0.04}
TEMPERATURE=${TEMPERATURE:-0.9}
MAX_COMPLETION_LENGTH=${MAX_COMPLETION_LENGTH:-1024}
# Cap vllm context at prompt(~256) + completion(1024) + slack = 1280. Keeping
# this tight (vs. the model's native 32k) lets vllm allocate fewer KV slots
# and reduces the colocate footprint.
VLLM_MAX_MODEL_LENGTH=${VLLM_MAX_MODEL_LENGTH:-1280}
NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1}
LOGGING_STEPS=${LOGGING_STEPS:-5}
SAVE_STEPS=${SAVE_STEPS:-100}
LORA_R=${LORA_R:-32}
# 0.35 leaves ~52 GB for training. 0.4 stress-tests cleanly for 2 steps but
# fragments the CUDA allocator over a longer run and OOMs in backward
# (~11 GB reserved-but-unallocated). The expandable_segments knob set in
# env.sh helps; combined with 0.35 it gives a safe steady-state margin.
VLLM_GPU_UTIL=${VLLM_GPU_UTIL:-0.35}
WARMUP_RATIO=${WARMUP_RATIO:-0.03}

mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/logs"

# Tee everything to a timestamped log file alongside live stdout so you can
# `tail -f` from another shell while training runs in tmux. nvidia-smi runs
# in the background to capture VRAM headroom (logged every 30s).
TS=$(date +%Y%m%d-%H%M%S)
TRAIN_LOG="$OUTPUT_DIR/logs/train-${TS}.log"
VRAM_LOG="$OUTPUT_DIR/logs/vram-${TS}.csv"
echo "[run_train] log: $TRAIN_LOG"
echo "[run_train] vram: $VRAM_LOG"

nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu \
  --format=csv -l 30 > "$VRAM_LOG" 2>&1 &
NV_PID=$!
trap 'kill $NV_PID 2>/dev/null || true' EXIT

uv run accelerate launch --num_processes 1 -m src.train_grpo \
  --model_name_or_path "$MODEL" \
  --output_dir "$OUTPUT_DIR" \
  --num_generations "$NUM_GENERATIONS" \
  --max_completion_length "$MAX_COMPLETION_LENGTH" \
  --temperature "$TEMPERATURE" \
  --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE" \
  --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
  --learning_rate "$LEARNING_RATE" \
  --warmup_ratio "$WARMUP_RATIO" \
  --beta "$BETA" \
  --num_train_epochs "$NUM_TRAIN_EPOCHS" \
  --logging_steps "$LOGGING_STEPS" \
  --save_steps "$SAVE_STEPS" \
  --lora_r "$LORA_R" \
  --bf16 True \
  --gradient_checkpointing True \
  --use_vllm True \
  --vllm_mode colocate \
  --vllm_gpu_memory_utilization "$VLLM_GPU_UTIL" \
  --vllm_max_model_length "$VLLM_MAX_MODEL_LENGTH" \
  --log_completions True \
  --report_to wandb \
  2>&1 | tee "$TRAIN_LOG"
