#!/usr/bin/env bash
# Shared env for RunPod runs. Source this from any script (or your shell):
#
#   source scripts/env.sh
#
# Puts the venv, uv cache, and HF cache on the /workspace network volume so
# nothing lands on the small (~30G) overlayfs root that gets wiped when the
# pod is rebuilt.

# Keep all heavy artifacts on the network volume.
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-/workspace/venv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/workspace/uv-cache}"
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export TMPDIR="${TMPDIR:-/workspace/tmp}"
mkdir -p "$HF_HOME" "$UV_CACHE_DIR" "$TMPDIR"

# expandable_segments lets the CUDA caching allocator coalesce fragmented
# reservations. Without this, GRPO's variable-length rollouts fragment the
# allocator over time and the backward pass OOMs even when total used VRAM
# is well below capacity (we observed 11 GiB reserved-but-unallocated when
# the trainer needed a contiguous 7.6 GiB block).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Faster HF downloads when hf_transfer is installed (it's a torch dep chain dep).
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

# uv from the official install lives in ~/.local/bin; system uv may also exist.
export PATH="$HOME/.local/bin:$PATH"
