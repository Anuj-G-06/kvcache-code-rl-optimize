"""Tests for partial-credit correctness scoring."""
from __future__ import annotations

from thinking_rl.rewards import correctness_reward


def test_all_asserts_pass_returns_one():
    text = "<answer>\ndef add(a,b):\n    return a+b\n</answer>"
    gt = "assert add(1,2) == 3\nassert add(-1,1) == 0"
    scores = correctness_reward([text], ground_truths=[gt])
    assert scores[0] == 1.0


def test_half_asserts_pass_returns_half():
    """Code passes 1 of 2 asserts — score should be 0.5."""
    text = "<answer>\ndef add(a,b):\n    return a+b\n</answer>"
    gt = "assert add(1,2) == 3\nassert add(1,2) == 999"  # 2nd assert fails
    scores = correctness_reward([text], ground_truths=[gt])
    assert abs(scores[0] - 0.5) < 0.01


def test_all_fail_returns_zero():
    text = "<answer>\ndef add(a,b):\n    return 999\n</answer>"
    gt = "assert add(1,2) == 3\nassert add(3,4) == 7"
    scores = correctness_reward([text], ground_truths=[gt])
    assert scores[0] == 0.0


def test_no_code_returns_zero():
    text = "I don't know."
    gt = "assert add(1,2) == 3"
    scores = correctness_reward([text], ground_truths=[gt])
    assert scores[0] == 0.0


def test_markdown_fence_scores_correctly():
    """Lenient extraction: markdown fence should work for correctness too."""
    text = "Here's my solution:\n```python\ndef add(a,b):\n    return a+b\n```"
    gt = "assert add(1,2) == 3"
    scores = correctness_reward([text], ground_truths=[gt])
    assert scores[0] == 1.0
