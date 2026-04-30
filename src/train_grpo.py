"""GRPO training entrypoint.

Single-GPU, LoRA, vLLM colocate. Designed for one A100 80GB or H100.

Run via the wrapper (recommended):

    bash scripts/run_train.sh

Or directly:

    accelerate launch --num_processes 1 -m src.train_grpo \\
        --model_name_or_path Qwen/Qwen3.5-4B-Base \\
        --output_dir out/qwen3p5-4b-grpo-gsm8k \\
        --num_generations 8 --max_completion_length 1024 \\
        --learning_rate 1e-6 --beta 0.04 --temperature 0.9 \\
        --per_device_train_batch_size 8 --gradient_accumulation_steps 4 \\
        --bf16 --gradient_checkpointing \\
        --use_vllm --vllm_mode colocate --vllm_gpu_memory_utilization 0.5 \\
        --num_train_epochs 1 --logging_steps 5 --save_steps 100 \\
        --report_to wandb
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from transformers import AutoTokenizer, HfArgumentParser
from trl import GRPOConfig, GRPOTrainer

from src.data import load_gsm8k_train
from src.rewards import REWARD_FUNCS


@dataclass
class ScriptArgs:
    model_name_or_path: str = field(
        default="Qwen/Qwen3.5-4B-Base",
        metadata={"help": "HF Hub id or local path of the base model."},
    )
    max_train_samples: int | None = field(
        default=None,
        metadata={"help": "Truncate GSM8K train for smoke tests."},
    )
    lora_r: int = field(default=32)
    lora_alpha: int = field(default=64)
    lora_dropout: float = field(default=0.0)
    lora_target_modules: str = field(
        default="all-linear",
        metadata={"help": "Comma-separated list, or 'all-linear'."},
    )


def build_lora_config(args: ScriptArgs):
    from peft import LoraConfig

    if args.lora_target_modules.strip() == "all-linear":
        target_modules = "all-linear"
    else:
        target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
    return LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )


def main() -> None:
    parser = HfArgumentParser((ScriptArgs, GRPOConfig))
    script_args, grpo_args = parser.parse_args_into_dataclasses()

    # Light-touch defaults: only fill things that GRPOConfig leaves as None.
    if not grpo_args.output_dir:
        grpo_args.output_dir = "out/qwen3p5-4b-grpo-gsm8k"
    if grpo_args.bf16 is None:
        grpo_args.bf16 = True
    # If wandb is configured but the user didn't pick a reporter, opt them in.
    if grpo_args.report_to in (None, "none", []) and os.environ.get("WANDB_API_KEY"):
        grpo_args.report_to = ["wandb"]

    print(f"[train] model={script_args.model_name_or_path}")
    print(f"[train] output_dir={grpo_args.output_dir}")
    print(f"[train] num_generations={grpo_args.num_generations}")
    print(f"[train] per_device_train_batch_size={grpo_args.per_device_train_batch_size}")
    print(f"[train] gradient_accumulation_steps={grpo_args.gradient_accumulation_steps}")
    print(
        f"[train] lr={grpo_args.learning_rate} beta={grpo_args.beta} "
        f"temp={grpo_args.temperature} max_completion={grpo_args.max_completion_length}"
    )
    print(
        f"[train] use_vllm={grpo_args.use_vllm} mode={grpo_args.vllm_mode} "
        f"gpu_util={grpo_args.vllm_gpu_memory_utilization}"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        script_args.model_name_or_path, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = load_gsm8k_train(max_samples=script_args.max_train_samples)
    print(f"[train] dataset rows: {len(train_ds)}")

    peft_config = build_lora_config(script_args)

    trainer = GRPOTrainer(
        model=script_args.model_name_or_path,
        reward_funcs=REWARD_FUNCS,
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    trainer.train()
    trainer.save_model(grpo_args.output_dir)
    tokenizer.save_pretrained(grpo_args.output_dir)
    print(f"[train] done. adapter saved to {grpo_args.output_dir}")


if __name__ == "__main__":
    main()
