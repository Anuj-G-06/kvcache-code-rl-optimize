from __future__ import annotations

from thinking_rl.rewards import format_reward


def test_full_format_scores_one():
    text = "<think>reasoning</think><answer>code</answer>"
    assert format_reward([text])[0] == 1.0


def test_only_think_scores_third():
    """Partial credit: <think> present but no <answer> -> 1/3."""
    text = "<think>reasoning</think>\ncode"
    score = format_reward([text])[0]
    assert abs(score - 1/3) < 0.01


def test_markdown_fence_alternative_scores_two_thirds():
    """If model uses markdown fence instead of <answer>, partial credit."""
    text = "<think>reasoning</think>\n```python\ndef f(): pass\n```"
    score = format_reward([text])[0]
    assert 0.6 <= score <= 0.8


def test_bare_code_no_format_scores_third():
    """Model ignores format entirely but writes code. Third of a credit for effort."""
    text = "def f():\n    return 1"
    score = format_reward([text])[0]
    assert abs(score - 1/3) < 0.01


def test_no_code_no_tags_scores_zero():
    text = "I don't know how to solve this."
    assert format_reward([text])[0] == 0.0
