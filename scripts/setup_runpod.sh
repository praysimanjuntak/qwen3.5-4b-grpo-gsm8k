#!/usr/bin/env bash
# One-shot bootstrap for a fresh RunPod GPU pod.
#
# Targets RunPod's default H100/A100 image (NVIDIA driver 570.x, CUDA 12.8).
# We pin torch to the cu128 wheel index in pyproject.toml so the install
# matches the host driver. The venv, uv cache, and HF cache all live on the
# /workspace network volume — see scripts/env.sh.
#
#   bash scripts/setup_runpod.sh
#
# Expects HF_TOKEN (and optionally WANDB_API_KEY) to already be in env.

set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source scripts/env.sh

# 1. uv (no-op if already installed). Prefer system uv if present.
if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

# 2. Sync deps into the workspace venv. NOT nuking the existing one — uv will
#    reuse cached wheels and only patch what changed.
echo "[setup] uv sync (with gpu extras) -> $UV_PROJECT_ENVIRONMENT"
uv sync --extra gpu

# 3. Optional: flash-attn for ~20% faster training forward. Source build
#    needs torch already in env, hence --no-build-isolation. Skip on failure;
#    transformers falls back to PyTorch SDPA which is fast enough on H100.
if [[ "${INSTALL_FLASH_ATTN:-0}" == "1" ]]; then
  echo "[setup] installing flash-attn (this can take ~10-30 min from source)"
  uv sync --extra gpu --extra flash || \
    echo "[setup] flash-attn install failed; continuing without it"
fi

# 4. HF login from env so the script does not block on a prompt.
if [[ -n "${HF_TOKEN:-}" ]]; then
  echo "[setup] hf login"
  uv run huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential || true
else
  echo "[setup] WARNING: HF_TOKEN not set; private/gated downloads will fail"
fi

# 5. wandb login (optional)
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  echo "[setup] wandb login"
  uv run wandb login --relogin "$WANDB_API_KEY" || true
fi

# 6. Pre-download the base model into HF_HOME so training start is not
#    interrupted by network throughput issues mid-rollout.
echo "[setup] prefetching Qwen/Qwen3.5-4B-Base into $HF_HOME"
uv run python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-4B-Base')"

# 7. GPU sanity print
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
