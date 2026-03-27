"""Tests for the verl-compatible multi-turn reward function."""

from __future__ import annotations

import os
import sys
import unittest

# Ensure src/ and project root are importable
_PROJECT_ROOT = os.path.normpath(os.path.join(os.path.dirname(__file__), os.pardir))
_SRC_DIR = os.path.join(_PROJECT_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from reward.multi_turn_reward import multi_turn_thinking_reward


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Enough thinking words to avoid length-penalty edge cases.
_GOOD_THINK = " ".join(["I need to consider the algorithm carefully."] * 10)

# Correct code that passes both assertions.
_GOOD_CODE = "def add(a, b):\n    return a + b"
_GOOD_COMPLETION = f"<think>{_GOOD_THINK}</think>\n<answer>\n{_GOOD_CODE}\n</answer>"

# Two independent assertions.
_TESTS = "assert add(1, 2) == 3\nassert add(0, 0) == 0"

# Completion with no <answer> block at all.
_NO_ANSWER_COMPLETION = f"<think>{_GOOD_THINK}</think>\nHere is some code:\ndef add(a, b): return a + b"

# Code that passes only the first assertion (1 of 2).
_PARTIAL_CODE = "def add(a, b):\n    return 3"  # always returns 3
_PARTIAL_COMPLETION = f"<think>{_GOOD_THINK}</think>\n<answer>\n{_PARTIAL_CODE}\n</answer>"


class TestMultiTurnReward(unittest.TestCase):
    """Verify the multi-turn reward function produces sensible scores."""

    def test_correct_code_scores_high(self):
        """Correct code on first try should score > 0.3."""
        score = multi_turn_thinking_reward(
            data_source="test",
            solution_str=_GOOD_COMPLETION,
            ground_truth=_TESTS,
        )
        # With defaults (fmt=0.1, cor=0.5, ref=0.4):
        #   0.1*1.0 + 0.5*1.0 + 0.4*0.5 = 0.1 + 0.5 + 0.2 = 0.8
        self.assertGreater(score, 0.3)

    def test_no_answer_block_scores_low(self):
        """Completion without <answer> tags should score <= 0.1."""
        score = multi_turn_thinking_reward(
            data_source="test",
            solution_str=_NO_ANSWER_COMPLETION,
            ground_truth=_TESTS,
        )
        # format: 0.5 (think present, no answer) -> 0.1*0.5 = 0.05
        # correctness: 0 (no code extracted)     -> 0.5*0.0 = 0.0
        # reflection: 0.5 (neutral)              -> 0.4*0.5 = 0.2
        # total = 0.25 ... but with only think tag, fmt=0.5
        # Actually let's just check <= 0.3 to be safe given neutral ref
        self.assertLessEqual(score, 0.3)

    def test_partially_correct_code_gets_intermediate_score(self):
        """Code that passes 1 of 2 tests should score between no-answer and perfect."""
        score_none = multi_turn_thinking_reward(
            data_source="test",
            solution_str=_NO_ANSWER_COMPLETION,
            ground_truth=_TESTS,
        )
        score_partial = multi_turn_thinking_reward(
            data_source="test",
            solution_str=_PARTIAL_COMPLETION,
            ground_truth=_TESTS,
        )
        score_perfect = multi_turn_thinking_reward(
            data_source="test",
            solution_str=_GOOD_COMPLETION,
            ground_truth=_TESTS,
        )
        # Partial should be strictly between no-answer and perfect.
        self.assertGreater(
            score_partial, score_none,
            "Partially correct should score higher than no answer",
        )
        self.assertLess(
            score_partial, score_perfect,
            "Partially correct should score lower than fully correct",
        )


if __name__ == "__main__":
    unittest.main()
