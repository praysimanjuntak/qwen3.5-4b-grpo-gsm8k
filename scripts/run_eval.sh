#!/usr/bin/env bash
# Run before/after eval on GSM8K-test and MATH-500.
#
#   bash scripts/run_eval.sh                     # eval base model
#   ADAPTER=out/qwen3p5-4b-grpo-gsm8k bash scripts/run_eval.sh   # eval LoRA

set -euo pipefail

cd "$(dirname "$0")/.."

# uv is installed in ~/.local/bin by setup_runpod.sh; ensure it's on PATH.
export PATH="$HOME/.local/bin:$PATH"

# Ensure GPU extras are installed (vllm etc). No-op if already in sync.
uv sync --extra gpu

MODEL=${MODEL:-Qwen/Qwen3.5-4B-Base}
ADAPTER=${ADAPTER:-}
TAG=${TAG:-$( [[ -n "$ADAPTER" ]] && echo "grpo" || echo "base" )}

mkdir -p results

ADAPTER_FLAG=""
if [[ -n "$ADAPTER" ]]; then
  ADAPTER_FLAG="--adapter $ADAPTER"
fi

uv run python -m src.eval \
  --model "$MODEL" $ADAPTER_FLAG \
  --eval_dataset gsm8k \
  --output "results/eval_${TAG}_gsm8k.json"

uv run python -m src.eval \
  --model "$MODEL" $ADAPTER_FLAG \
  --eval_dataset math500 \
  --output "results/eval_${TAG}_math500.json"

echo "[eval] results/eval_${TAG}_*.json"
