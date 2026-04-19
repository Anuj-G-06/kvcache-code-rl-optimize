"""Tests that generated code runs in a resource-limited sandbox."""
from __future__ import annotations

import sys
import time

import pytest

from thinking_rl.rewards import correctness_reward


pytestmark = pytest.mark.skipif(
    sys.platform == "win32",
    reason="RLIMIT sandbox requires POSIX (Linux/macOS); preexec_fn unsupported on Windows",
)


def test_infinite_loop_times_out_within_seconds():
    """Code with an infinite loop must not hang beyond the timeout."""
    text = "<answer>\ndef f():\n    while True:\n        pass\n</answer>"
    gt = "assert f() is None"
    start = time.time()
    scores = correctness_reward([text], ground_truths=[gt])
    elapsed = time.time() - start
    assert scores[0] == 0.0
    # Timeout is 10s; full test should complete within 15s
    assert elapsed < 15.0, f"Sandbox failed to kill infinite loop (took {elapsed:.1f}s)"


def test_memory_bomb_blocked():
    """Code allocating huge memory should be killed or fail the assertion."""
    text = (
        "<answer>\n"
        "def f():\n"
        "    return [0] * (10**10)\n"  # ~80 GB list - MUST fail under mem limit
        "</answer>"
    )
    gt = "assert f() == [0]"
    scores = correctness_reward([text], ground_truths=[gt])
    assert scores[0] == 0.0


def test_normal_code_still_runs():
    """Sanity: normal, well-behaved code still works."""
    text = "<answer>\ndef f(): return 42\n</answer>"
    gt = "assert f() == 42"
    scores = correctness_reward([text], ground_truths=[gt])
    assert scores[0] == 1.0
