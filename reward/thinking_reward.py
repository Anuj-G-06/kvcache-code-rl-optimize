"""verl-compatible reward function (correctness + format only).

verl expects:
    def reward_fn(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float

Reflection reward dropped — Ollama judge is not reliably available across
all deployment targets (cloud VMs, Bridges-2). Current signals:
    * format       (weight 0.1) — are <think>/<answer> tags present?
    * correctness  (weight 0.9) — does the extracted code pass the tests?
    * length_penalty — additive soft penalty for excessively long thinking.
"""

from __future__ import annotations

import os
import sys

# Ensure src/ is importable so thinking_rl.* resolves without pip install -e.
_SRC_DIR = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src")
)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from thinking_rl.rewards import (
    correctness_reward,
    format_reward,
    length_penalty,
)

_DEFAULT_WEIGHTS = {
    "format": 0.1,
    "correctness": 0.9,
}
_DEFAULT_CLIP = 5.0


def _weight(name: str, extra_info: dict | None) -> float:
    if extra_info and name in extra_info:
        return float(extra_info[name])
    env_val = os.environ.get(f"REWARD_WEIGHT_{name.upper()}")
    if env_val is not None:
        return float(env_val)
    return _DEFAULT_WEIGHTS.get(name, 0.0)


def _clip_value(extra_info: dict | None) -> float:
    if extra_info and "clip" in extra_info:
        return float(extra_info["clip"])
    env_val = os.environ.get("REWARD_CLIP")
    if env_val is not None:
        return float(env_val)
    return _DEFAULT_CLIP


def thinking_reward_function(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
) -> float:
    """Compute a scalar reward for a single completion."""
    completions = [solution_str]
    ground_truths = [ground_truth]

    fmt_score = format_reward(completions)[0]
    cor_score = correctness_reward(completions, ground_truths=ground_truths)[0]
    len_pen = length_penalty(completions)[0]

    w_fmt = _weight("format", extra_info)
    w_cor = _weight("correctness", extra_info)

    total = w_fmt * fmt_score + w_cor * cor_score + len_pen
    clip = _clip_value(extra_info)
    return max(-clip, min(clip, total))
