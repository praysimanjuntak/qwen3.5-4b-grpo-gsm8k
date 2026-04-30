"""Dataset loading and prompt formatting.

The base model has no chat template wired in for instruction-following, so we use
a fixed plain-text instruction format. Same template at train and eval time.
"""

from __future__ import annotations

from typing import Any

from datasets import Dataset, load_dataset


SYSTEM_PROMPT = (
    "You are a careful math expert. Solve the problem step by step, "
    "showing your reasoning. End your response with the final answer "
    "on its own line in the form \\boxed{ANSWER}."
)


def format_prompt(question: str) -> str:
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Problem: {question.strip()}\n\n"
        f"Solution:\n"
    )


def _gsm8k_gold(answer_field: str) -> str:
    """GSM8K answers look like '... #### 18'. Extract the bit after '####'."""
    if "####" in answer_field:
        return answer_field.rsplit("####", 1)[-1].strip()
    return answer_field.strip()


def load_gsm8k_train(max_samples: int | None = None) -> Dataset:
    ds = load_dataset("openai/gsm8k", "main", split="train")

    def _map(ex: dict[str, Any]) -> dict[str, Any]:
        return {
            "prompt": format_prompt(ex["question"]),
            "answer": _gsm8k_gold(ex["answer"]),
            "task": "gsm8k",
        }

    ds = ds.map(_map, remove_columns=ds.column_names)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_gsm8k_test(max_samples: int | None = None) -> Dataset:
    ds = load_dataset("openai/gsm8k", "main", split="test")

    def _map(ex: dict[str, Any]) -> dict[str, Any]:
        return {
            "prompt": format_prompt(ex["question"]),
            "answer": _gsm8k_gold(ex["answer"]),
            "task": "gsm8k",
        }

    ds = ds.map(_map, remove_columns=ds.column_names)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_math500(max_samples: int | None = None) -> Dataset:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")

    def _map(ex: dict[str, Any]) -> dict[str, Any]:
        return {
            "prompt": format_prompt(ex["problem"]),
            "answer": ex["answer"].strip(),
            "task": "math",
        }

    ds = ds.map(_map, remove_columns=ds.column_names)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds


def load_eval_dataset(name: str, max_samples: int | None = None) -> Dataset:
    if name == "gsm8k":
        return load_gsm8k_test(max_samples)
    if name == "math500":
        return load_math500(max_samples)
    raise ValueError(f"unknown eval dataset: {name}")
