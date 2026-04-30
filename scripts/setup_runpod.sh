#!/usr/bin/env bash
# One-shot bootstrap for a fresh RunPod GPU pod.
# Tested on the "PyTorch 2.5 / CUDA 12.4 / Ubuntu 22.04" template.
#
#   bash scripts/setup_runpod.sh
#
# Expects HF_TOKEN (and optionally WANDB_API_KEY) to already be in env.

set -euo pipefail

cd "$(dirname "$0")/.."

# 1. uv (no-op if already installed)
if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 2. Python + deps. The 'gpu' extra pulls vllm + bitsandbytes + flash-attn.
echo "[setup] uv sync (with gpu extras)"
uv sync --extra gpu

# 3. HF login from env so the script does not block on a prompt.
if [[ -n "${HF_TOKEN:-}" ]]; then
  echo "[setup] hf login"
  uv run huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential || true
else
  echo "[setup] WARNING: HF_TOKEN not set; private/gated downloads will fail"
fi

# 4. wandb login (optional)
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  echo "[setup] wandb login"
  uv run wandb login --relogin "$WANDB_API_KEY" || true
fi

# 5. Pre-download the base model so training start is not interrupted by
#    network throughput issues mid-rollout.
echo "[setup] prefetching Qwen/Qwen3.5-4B-Base"
uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-4B-Base')"

# 6. GPU sanity print
uv run python - <<'PY'
import torch
print("[setup] torch", torch.__version__, "cuda", torch.version.cuda)
print("[setup] cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("[setup] device:", torch.cuda.get_device_name(0))
    free, total = torch.cuda.mem_get_info()
    print(f"[setup] vram free/total: {free/1e9:.1f}/{total/1e9:.1f} GB")
PY

echo "[setup] done. next: bash scripts/run_train.sh"
