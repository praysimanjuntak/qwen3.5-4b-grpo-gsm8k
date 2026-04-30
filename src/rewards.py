"""Verifiable rewards for GRPO on math reasoning.

Two reward functions:

- correctness_reward: 1.0 if the final boxed answer matches the gold answer, else 0.0.
- format_reward:       0.2 if the completion contains a well-formed \\boxed{...}, else 0.0.

The format reward is intentionally small so it cannot dominate correctness once the
model learns the format. It exists to give early-training gradient signal when the
base model rarely produces a parseable answer.

Reward callables follow the TRL GRPOTrainer signature:

    def reward(prompts, completions, **kwargs) -> list[float]

Extra dataset columns (e.g. ``answer``) are forwarded as keyword arguments where
the value is a list parallel to ``completions``.
"""

from __future__ import annotations

import re
from typing import Any

# Last \boxed{...} in a string. We accept nested braces one level deep, which
# covers things like \boxed{\frac{1}{2}}.
_BOXED_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}")

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def extract_boxed(text: str) -> str | None:
    """Return the contents of the LAST \\boxed{...} in ``text`` or None."""
    matches = _BOXED_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def _normalize_number(s: str) -> str | None:
    """Normalize a string that should represent a number.

    Strips $ , whitespace and trailing punctuation; returns the canonical form
    of the first numeric literal found, or None if there is none.
    """
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").replace("\\$", "").strip()
    s = s.rstrip(".")
    m = _NUMBER_RE.search(s)
    if not m:
        return None
    n = m.group(0)
    # Drop trailing zeros for floats so "18" == "18.0" == "18.00".
    if "." in n:
        n = n.rstrip("0").rstrip(".") or "0"
    return n


def _gsm8k_match(pred: str | None, gold: str) -> bool:
    p = _normalize_number(pred or "")
    g = _normalize_number(gold)
    return p is not None and g is not None and p == g


def _math_match(pred: str | None, gold: str) -> bool:
    """Use math-verify if available, otherwise fall back to numeric match."""
    if pred is None:
        return False
    try:
        from math_verify import parse, verify  # type: ignore
    except Exception:
        return _gsm8k_match(pred, gold)
    try:
        gold_parsed = parse(gold)
        pred_parsed = parse(pred)
        return bool(verify(gold_parsed, pred_parsed))
    except Exception:
        return _gsm8k_match(pred, gold)


def _to_text(c: Any) -> str:
    """Completions may be plain strings or chat-style lists of message dicts."""
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[-1], dict):
        return c[-1].get("content", "")
    return str(c)


def correctness_reward(
    prompts: list[Any] | None = None,
    completions: list[Any] | None = None,
    *,
    answer: list[str] | None = None,
    task: list[str] | None = None,
    **_: Any,
) -> list[float]:
    """1.0 if extracted boxed answer matches gold, else 0.0.

    ``task`` is an optional per-row tag in {"gsm8k", "math"} controlling the
    matcher. Defaults to numeric match (gsm8k) when missing.
    """
    completions = completions or []
    answer = answer or [""] * len(completions)
    task = task or ["gsm8k"] * len(completions)
    out: list[float] = []
    for c, gold, t in zip(completions, answer, task):
        pred = extract_boxed(_to_text(c))
        if pred is None:
            out.append(0.0)
            continue
        ok = _math_match(pred, gold) if t == "math" else _gsm8k_match(pred, gold)
        out.append(1.0 if ok else 0.0)
    return out


def format_reward(
    prompts: list[Any] | None = None,
    completions: list[Any] | None = None,
    **_: Any,
) -> list[float]:
    """0.2 if a \\boxed{...} is present in the completion, else 0.0."""
    completions = completions or []
    return [0.2 if extract_boxed(_to_text(c)) is not None else 0.0 for c in completions]


REWARD_FUNCS = [correctness_reward, format_reward]
