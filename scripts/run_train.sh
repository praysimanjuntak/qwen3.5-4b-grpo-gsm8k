#!/usr/bin/env bash
# Headline training command. One A100 80GB or H100.
#
#   bash scripts/run_train.sh
#
# Override anything via env, e.g.:
#   MODEL=Qwen/Qwen3.5-2B-Base NUM_GENERATIONS=4 bash scripts/run_train.sh

set -euo pipefail

cd "$(dirname "$0")/.."

# uv is installed in ~/.local/bin by setup_runpod.sh; ensure it's on PATH.
export PATH="$HOME/.local/bin:$PATH"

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
VLLM_MAX_MODEL_LENGTH=${VLLM_MAX_MODEL_LENGTH:-2048}
NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-1}
LOGGING_STEPS=${LOGGING_STEPS:-5}
SAVE_STEPS=${SAVE_STEPS:-100}
LORA_R=${LORA_R:-32}
VLLM_GPU_UTIL=${VLLM_GPU_UTIL:-0.5}
WARMUP_RATIO=${WARMUP_RATIO:-0.03}

mkdir -p "$OUTPUT_DIR"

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
  --report_to wandb
