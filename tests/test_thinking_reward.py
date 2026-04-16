"""Tests for the simplified reward wrapper (no reflection)."""
from __future__ import annotations

import pytest


def test_no_reflection_weight():
    """Reflection weight should be 0 or not in _DEFAULT_WEIGHTS; correctness 0.9, format 0.1."""
    from reward.thinking_reward import _DEFAULT_WEIGHTS
    assert _DEFAULT_WEIGHTS.get("reflection", 0.0) == 0.0
    assert _DEFAULT_WEIGHTS["correctness"] == 0.9
    assert _DEFAULT_WEIGHTS["format"] == 0.1


def test_correct_code_scores_near_one():
    """A well-formatted, correct solution should score ~1.0 (0.9 correctness + 0.1 format)."""
    from reward.thinking_reward import thinking_reward_function

    solution = (
        "<think>I need to sum two integers. "
        "Edge cases: negative numbers work with + operator. "
        "Time complexity O(1). Let me trace through add(1,2) = 3. Correct.</think>"
        "<answer>\ndef add(a, b):\n    return a + b\n</answer>"
    )
    ground_truth = "assert add(1, 2) == 3\nassert add(-1, 1) == 0"
    score = thinking_reward_function("mbpp", solution, ground_truth)
    assert 0.95 <= score <= 1.05, f"Expected ~1.0, got {score}"


def test_wrong_code_loses_correctness():
    """Correct format but wrong code: keeps format 0.1, loses correctness 0.9 -> ~0.1."""
    from reward.thinking_reward import thinking_reward_function

    solution = (
        "<think>Enough words to pass the substance guard: algorithm plan here, "
        "edge cases handled, complexity O(1), verified with example 1+2=99 apparently.</think>"
        "<answer>\ndef add(a, b):\n    return 99\n</answer>"
    )
    ground_truth = "assert add(1, 2) == 3"
    score = thinking_reward_function("mbpp", solution, ground_truth)
    assert -0.1 <= score <= 0.2, f"Expected ~0.1 (format only), got {score}"


def test_no_ollama_import_needed():
    """Module should import without OllamaJudge or a running Ollama."""
    # Just importing should not try to connect to Ollama
    import reward.thinking_reward as trm
    # _judge global should be gone OR still None (never initialized)
    assert getattr(trm, "_judge", None) is None
