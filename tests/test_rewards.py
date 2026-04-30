"""Local-runnable tests for the reward functions. No GPU needed."""

from src.rewards import (
    correctness_reward,
    extract_boxed,
    format_reward,
)


def test_extract_boxed_basic():
    assert extract_boxed("answer is \\boxed{42}") == "42"
    assert extract_boxed("nope") is None
    # last box wins
    assert extract_boxed("\\boxed{1} ... \\boxed{2}") == "2"
    # one level of nested braces
    assert extract_boxed("\\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"


def test_correctness_reward_gsm8k_numeric():
    completions = [
        "The answer is \\boxed{18}.",
        "I think it is \\boxed{17}.",
        "no box at all",
        "with commas \\boxed{1,234}",
        "with dollar \\boxed{$72}",
        "as float \\boxed{18.00}",
    ]
    answers = ["18", "18", "18", "1234", "72", "18"]
    r = correctness_reward(completions=completions, answer=answers)
    assert r == [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]


def test_format_reward():
    completions = ["has \\boxed{1}", "no box", "trailing \\boxed{x}"]
    assert format_reward(completions=completions) == [0.2, 0.0, 0.2]


def test_chat_style_completion_dict():
    chat = [[{"role": "assistant", "content": "ok \\boxed{7}"}]]
    assert correctness_reward(completions=chat, answer=["7"]) == [1.0]
    assert format_reward(completions=chat) == [0.2]


def test_math_task_routes_to_math_verify_when_available():
    # Even without math-verify, equivalent numeric forms must match.
    completions = ["\\boxed{0.5}"]
    r = correctness_reward(
        completions=completions, answer=["0.5"], task=["math"]
    )
    assert r == [1.0]
