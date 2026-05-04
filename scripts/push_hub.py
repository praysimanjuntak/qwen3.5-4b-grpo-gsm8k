"""Push the trained LoRA adapter to the Hugging Face Hub with a model card.

    uv run python scripts/push_hub.py \\
        --adapter out/qwen3p5-4b-grpo-gsm8k \\
        --repo_id <username>/qwen3.5-4b-grpo-gsm8k

Requires HF_TOKEN in env (huggingface-cli login also works).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, create_repo


CARD_TEMPLATE = """\
---
base_model: {base_model}
library_name: peft
tags:
- grpo
- trl
- reasoning
- math
- lora
license: apache-2.0
datasets:
- openai/gsm8k
- HuggingFaceH4/MATH-500
---

# {repo_id}

LoRA adapter for `{base_model}`, trained with **GRPO** (Group Relative Policy
Optimization) on **GSM8K**, using two verifiable rewards:

- **correctness**: 1.0 if the final boxed answer matches the gold answer.
- **format**: 0.2 if the completion contains a well-formed `\\boxed{{...}}`.

## Eval

| Dataset    | Base pass@1 | +GRPO pass@1 |
|------------|-------------|--------------|
| GSM8K test | {base_gsm8k} | {grpo_gsm8k} |
| MATH-500   | {base_math500} | {grpo_math500} |

Greedy decode, single sample per problem.

## How to load

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("{base_model}", torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "{repo_id}")
tok = AutoTokenizer.from_pretrained("{base_model}")
```

## Training setup

- Base: `{base_model}`
- Algorithm: GRPO via `trl.GRPOTrainer`
- Adapter: LoRA `r={lora_r}`, target `all-linear`
- Hardware: single A100 80GB / H100, vLLM colocate rollouts
- Reward signal: numeric correctness + light format reward

Code: <{code_url}>
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True, help="Local adapter directory.")
    p.add_argument("--repo_id", required=True, help="HF repo id like 'user/name'.")
    p.add_argument("--base_model", default="Qwen/Qwen3.5-4B-Base")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--results_dir", default="results")
    p.add_argument("--private", action="store_true")
    p.add_argument(
        "--code_url",
        default="https://github.com/praysimanjuntak/qwen3.5-4b-grpo-gsm8k",
        help="Source code link rendered in the model card.",
    )
    return p.parse_args()


def _load_pass_at_1(path: Path) -> str:
    if not path.exists():
        return "—"
    try:
        d = json.loads(path.read_text())
        return f"{d['pass@1']*100:.1f}%"
    except Exception:
        return "—"


def main() -> None:
    args = parse_args()
    adapter = Path(args.adapter)
    if not adapter.exists():
        raise SystemExit(f"adapter dir not found: {adapter}")

    rd = Path(args.results_dir)
    base_gsm8k = _load_pass_at_1(rd / "eval_base_gsm8k.json")
    grpo_gsm8k = _load_pass_at_1(rd / "eval_grpo_gsm8k.json")
    base_math500 = _load_pass_at_1(rd / "eval_base_math500.json")
    grpo_math500 = _load_pass_at_1(rd / "eval_grpo_math500.json")

    card = CARD_TEMPLATE.format(
        base_model=args.base_model,
        repo_id=args.repo_id,
        lora_r=args.lora_r,
        base_gsm8k=base_gsm8k,
        grpo_gsm8k=grpo_gsm8k,
        base_math500=base_math500,
        grpo_math500=grpo_math500,
        code_url=args.code_url,
    )
    (adapter / "README.md").write_text(card)
    print(f"[push] wrote {adapter / 'README.md'}")

    create_repo(args.repo_id, exist_ok=True, private=args.private)
    api = HfApi()
    # Skip intermediate checkpoint-* dirs (each ~300MB, 19 of them) and the
    # completions parquet dump (training-time rollouts, not useful to consumers).
    api.upload_folder(
        folder_path=str(adapter),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="upload GRPO LoRA adapter",
        ignore_patterns=[
            "checkpoint-*/**",
            "completions/**",
            "logs/**",
            "training_args.bin",
        ],
    )
    print(f"[push] pushed to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
