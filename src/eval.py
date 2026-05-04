"""Offline eval with vLLM. Computes pass@1 and dumps rollouts.

Examples:

    # base model on GSM8K test
    uv run python -m src.eval --model Qwen/Qwen3.5-4B-Base \\
        --eval_dataset gsm8k --output results/eval_base_gsm8k.json

    # LoRA adapter on MATH-500 (merged into base before vLLM load)
    uv run python -m src.eval --model Qwen/Qwen3.5-4B-Base \\
        --adapter out/qwen3p5-4b-grpo-gsm8k \\
        --eval_dataset math500 --output results/eval_grpo_math500.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.data import load_eval_dataset
from src.rewards import correctness_reward, extract_boxed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Base model HF id or path.")
    p.add_argument("--adapter", default=None, help="Optional LoRA adapter dir.")
    p.add_argument("--max_lora_rank", type=int, default=32,
                   help="Must be >= the LoRA rank used during training.")
    p.add_argument("--eval_dataset", choices=["gsm8k", "math500"], default="gsm8k")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--max_new_tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top_p", type=float, default=1.0)
    p.add_argument("--tensor_parallel_size", type=int, default=1)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--output", required=True, help="Output JSON path.")
    p.add_argument(
        "--rollouts_output",
        default=None,
        help="Optional JSONL with per-example prompt/completion/reward.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Late import: vLLM has heavy CUDA-only deps and we don't want to require it on the dev box.
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    ds = load_eval_dataset(args.eval_dataset, max_samples=args.max_samples)
    prompts = [row["prompt"] for row in ds]
    answers = [row["answer"] for row in ds]
    tasks = [row["task"] for row in ds]
    print(
        f"[eval] dataset={args.eval_dataset} n={len(prompts)} model={args.model}"
        + (f" + adapter={args.adapter}" if args.adapter else "")
    )

    # Always load the base model in vLLM and attach the LoRA at request time.
    # We don't pre-merge because peft.save_pretrained() emits the inner
    # text-only config and vLLM's qwen3_5 implementation only accepts the
    # multi-modal wrapping config of the original base.
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        dtype="bfloat16",
        enable_lora=bool(args.adapter),
        max_lora_rank=args.max_lora_rank if args.adapter else 16,
    )
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        n=1,
    )

    lora_request = (
        LoRARequest("grpo", 1, args.adapter) if args.adapter else None
    )
    outputs = llm.generate(prompts, sampling, lora_request=lora_request)
    completions = [o.outputs[0].text for o in outputs]
    rewards = correctness_reward(completions=completions, answer=answers, task=tasks)
    pass_at_1 = sum(rewards) / len(rewards) if rewards else 0.0

    summary = {
        "model": args.model,
        "adapter": args.adapter,
        "eval_dataset": args.eval_dataset,
        "n": len(prompts),
        "pass@1": pass_at_1,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "model_path": args.model,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[eval] pass@1={pass_at_1:.4f} -> {args.output}")

    rollouts_path = args.rollouts_output or os.path.splitext(args.output)[0] + ".rollouts.jsonl"
    Path(rollouts_path).parent.mkdir(parents=True, exist_ok=True)
    with open(rollouts_path, "w") as f:
        for i, (p, c, a, r) in enumerate(zip(prompts, completions, answers, rewards)):
            f.write(
                json.dumps(
                    {
                        "i": i,
                        "prompt": p,
                        "completion": c,
                        "gold": a,
                        "predicted_box": extract_boxed(c),
                        "reward": r,
                    }
                )
                + "\n"
            )
    print(f"[eval] rollouts -> {rollouts_path}")


if __name__ == "__main__":
    main()
