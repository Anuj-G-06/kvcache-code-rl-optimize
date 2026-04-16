"""verl-compatible reward function for multi-turn coding agent trajectories.

verl expects:
    def reward_fn(data_source: str, solution_str: str, ground_truth: str, extra_info=None) -> float

This module scores a multi-turn completion by:
  - format correctness  (reuses format_reward from thinking_rl.rewards)
  - partial correctness  (fraction of individual test assertions that pass)
  - neutral reflection   (fixed 0.5 — no judge call, for speed)
  - length penalty       (reuses length_penalty from thinking_rl.rewards)
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

# ---------------------------------------------------------------------------
# Ensure src/ is importable so thinking_rl.* resolves correctly.
# ---------------------------------------------------------------------------
_SRC_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from thinking_rl.rewards import format_reward, length_penalty  # noqa: E402

# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# ---------------------------------------------------------------------------
# Default weight / clip constants (overridable via env vars or extra_info)
# ---------------------------------------------------------------------------
_DEFAULT_WEIGHTS = {
    "format": 0.1,
    "correctness": 0.9,
}
_DEFAULT_CLIP = 5.0


def _weight(name: str, extra_info: dict | None) -> float:
    """Resolve a reward weight: extra_info dict  >  env var  >  built-in default."""
    if extra_info and name in extra_info:
        return float(extra_info[name])
    env_key = f"REWARD_WEIGHT_{name.upper()}"
    env_val = os.environ.get(env_key)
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


# ---------------------------------------------------------------------------
# Code extraction
# ---------------------------------------------------------------------------

def _extract_code(text: str) -> str | None:
    """Extract code from the last <answer> block, stripping markdown fences."""
    matches = _ANSWER_RE.findall(text)
    if not matches:
        return None
    answer = matches[-1].strip()
    # Strip ```python ... ``` or ``` ... ``` fences if present
    code = re.sub(r"^```[a-z]*\n?", "", answer, flags=re.MULTILINE)
    code = re.sub(r"\n?```\s*$", "", code, flags=re.MULTILINE)
    return code.strip() if code.strip() else None


# ---------------------------------------------------------------------------
# Partial correctness
# ---------------------------------------------------------------------------

def _partial_correctness(code: str, ground_truth: str, timeout: int = 10) -> float:
    """Run each test assertion individually and return the fraction passing.

    Splits *ground_truth* on newlines, treating each non-blank line that
    starts with ``assert`` as an independent test.  Lines that are not
    assertions (imports, blank lines, helper definitions) are kept as a
    shared preamble so that the assertions can reference helpers.

    Returns a float in [0.0, 1.0].
    """
    lines = ground_truth.strip().splitlines()

    # Separate preamble (non-assert lines) from assertions
    preamble_lines: list[str] = []
    assert_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("assert"):
            assert_lines.append(line)
        else:
            preamble_lines.append(line)

    if not assert_lines:
        # No individual assertions found — fall back to all-or-nothing
        return _run_all(code, ground_truth, timeout)

    preamble = "\n".join(preamble_lines)
    passed = 0

    for assertion in assert_lines:
        source = f"{code}\n\n{preamble}\n{assertion}"
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False)
        try:
            tmp.write(source)
            tmp.close()
            result = subprocess.run(
                [sys.executable, tmp.name],
                capture_output=True,
                timeout=timeout,
            )
            if result.returncode == 0:
                passed += 1
        except (subprocess.TimeoutExpired, Exception):  # noqa: BLE001
            pass  # counts as failure
        finally:
            try:
                os.unlink(tmp.name)
            except OSError:
                pass

    return passed / len(assert_lines)


def _run_all(code: str, tests: str, timeout: int = 10) -> bool:
    """Run code + full test string; return 1.0 if exit-code 0, else 0.0."""
    source = f"{code}\n\n{tests}"
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False)
    try:
        tmp.write(source)
        tmp.close()
        result = subprocess.run(
            [sys.executable, tmp.name],
            capture_output=True,
            timeout=timeout,
        )
        return 1.0 if result.returncode == 0 else 0.0
    except (subprocess.TimeoutExpired, Exception):  # noqa: BLE001
        return 0.0
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def multi_turn_thinking_reward(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict | None = None,
) -> float:
    """Compute a scalar reward for a multi-turn completion (verl interface).

    Combines:
        w_fmt * format + w_cor * partial_correctness + w_ref * 0.5 + length_penalty

    The reflection component is fixed at 0.5 (neutral) to avoid the latency
    cost of an Ollama judge call during multi-turn rollouts.

    Returns a float clipped to [-clip, clip].
    """
    completions = [solution_str]

    # --- individual signals ---------------------------------------------------
    fmt_score = format_reward(completions)[0]

    code = _extract_code(solution_str)
    if code is not None and code.strip():
        cor_score = _partial_correctness(code, ground_truth)
    else:
        cor_score = 0.0

    len_pen = length_penalty(completions)[0]

    # --- weighted combination -------------------------------------------------
    w_fmt = _weight("format", extra_info)
    w_cor = _weight("correctness", extra_info)

    total = w_fmt * fmt_score + w_cor * cor_score + len_pen

    clip = _clip_value(extra_info)
    return max(-clip, min(clip, total))
