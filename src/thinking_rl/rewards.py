"""Reward functions for GRPO training.

Each function receives a list of model completions and returns a list of floats.
Pure functions — no state, no side effects. Easy to add new rewards or swap weights.

Reward signals:
  - format_reward:      does the completion have valid <think>/<answer> tags?
  - correctness_reward: does the extracted code pass the unit tests?
  - reflection_reward:  Ollama judge scores code reasoning quality (0-1).
  - length_penalty:     soft penalty for excessively long thinking chains.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

from thinking_rl.judge import OllamaJudge


# POSIX-only. On Windows, preexec_fn is unsupported - sandbox degrades to
# just the subprocess timeout.
_SANDBOX_AVAILABLE = sys.platform != "win32"

if _SANDBOX_AVAILABLE:
    import resource

    def _apply_sandbox_limits() -> None:
        """Called in the subprocess before exec. Limits CPU, memory, file size."""
        # CPU time: hard kill after 15s (subprocess timeout handles 10s soft kill)
        resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
        # Address space: 512 MB
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
        # File size: 10 MB
        resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
        # Max open files: 64
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        # No core dumps
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
else:
    _apply_sandbox_limits = None  # type: ignore[assignment]


_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_MARKDOWN_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)\n?```", re.DOTALL)
_DEF_START_RE = re.compile(r"^\s*(def |class |import |from )", re.MULTILINE)


def _strip_fences(text: str) -> str:
    """Remove markdown fences from already-extracted text."""
    text = re.sub(r"^```[a-z]*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n?```\s*$", "", text, flags=re.MULTILINE)
    return text.strip()


def _extract_code(text: str) -> str | None:
    """Try multiple extraction strategies, in order of preference.

    1. Content of last <answer> tag (preferred — matches system prompt)
    2. Content of last markdown fence (```python ... ```)
    3. Text from the first def/class/import to the end (bare code)

    Returns None only if no code-like content is found.
    """
    # Strategy 1: <answer> tag
    matches = _ANSWER_RE.findall(text)
    if matches:
        candidate = _strip_fences(matches[-1])
        if candidate:
            return candidate

    # Strategy 2: markdown fence
    fence_matches = _MARKDOWN_FENCE_RE.findall(text)
    if fence_matches:
        candidate = fence_matches[-1].strip()
        if candidate:
            return candidate

    # Strategy 3: bare code — take from first def/class/import onward
    match = _DEF_START_RE.search(text)
    if match:
        candidate = text[match.start():].strip()
        if candidate:
            return candidate

    return None


def _run_single_assertion(code: str, preamble: str, assertion: str, timeout: int = 10) -> bool:
    """Run code + shared preamble + one assertion in a sandboxed subprocess.

    On POSIX, applies RLIMIT_CPU/AS/FSIZE/NOFILE/CORE via preexec_fn to defend
    against infinite loops, memory bombs, fork bombs, and disk exhaustion from
    LLM-generated code. On Windows (where preexec_fn is unsupported), the
    sandbox degrades to the subprocess timeout alone.
    """
    source = f"{code}\n\n{preamble}\n{assertion}\n"
    tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False)
    try:
        tmp.write(source)
        tmp.close()
        kwargs: dict = {
            "capture_output": True,
            "timeout": timeout,
        }
        if _SANDBOX_AVAILABLE:
            kwargs["preexec_fn"] = _apply_sandbox_limits
        result = subprocess.run([sys.executable, tmp.name], **kwargs)
        return result.returncode == 0
    except (subprocess.TimeoutExpired, subprocess.SubprocessError, OSError):
        return False
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass


def _score_fraction_passing(code: str, ground_truth: str, timeout: int = 10) -> float:
    """Run each assertion individually, return fraction passing.

    Splits ground_truth on lines: lines starting with 'assert' are individual
    tests, others form a shared preamble (imports, helper defs).
    """
    lines = ground_truth.strip().splitlines()
    preamble_lines: list[str] = []
    assert_lines: list[str] = []
    for line in lines:
        if line.strip().startswith("assert"):
            assert_lines.append(line)
        else:
            preamble_lines.append(line)

    if not assert_lines:
        # Fall back to all-or-nothing for non-assert tests
        return 1.0 if _run_single_assertion(code, ground_truth, "", timeout) else 0.0

    preamble = "\n".join(preamble_lines)
    passed = sum(
        _run_single_assertion(code, preamble, a, timeout) for a in assert_lines
    )
    return passed / len(assert_lines)


def format_reward(completions: list[str], **_) -> list[float]:
    """Graduated format score in [0, 1].

    Gives positive signal even when format isn't perfect, so training has a
    gradient early on:

      +1/3 for <think>...</think> block present
      +1/3 for <answer>...</answer> block present
      +1/3 for any extractable code (answer tag, markdown fence, or bare def)

    Perfect format (tags + extractable code) -> 1.0.
    """
    scores = []
    for text in completions:
        score = 0.0
        if _THINK_RE.search(text):
            score += 1 / 3
        answer_match = _ANSWER_RE.search(text)
        if answer_match and answer_match.group(1).strip():
            score += 1 / 3
        # Any extractable code (uses lenient extractor)
        if _extract_code(text) is not None:
            score += 1 / 3
        scores.append(score)
    return scores


def correctness_reward(
    completions: list[str],
    ground_truths: list[str],
    **_,
) -> list[float]:
    """Score completions by fraction of ground_truth assertions passing.

    Returns a float in [0.0, 1.0] per completion. Uses lenient code extraction
    (`<answer>` tag > markdown fence > bare code).
    """
    scores: list[float] = []
    for text, gt in zip(completions, ground_truths):
        code = _extract_code(text)
        if code is None or not code.strip():
            scores.append(0.0)
            continue
        scores.append(_score_fraction_passing(code, gt))
    return scores


def reflection_reward(
    completions: list[str],
    prompts: list[str],
    ground_truths: list[str],
    judge: OllamaJudge | None = None,
    **_,
) -> list[float]:
    """Score the *quality of reasoning* using an Ollama judge model.

    The judge reads the <think> block and scores four code-reasoning dimensions:
      algorithm_choice, edge_cases, complexity, verification.

    Returns a float in [0, 1] per completion.
    If the judge is unavailable, returns 0.5 (neutral).
    """
    if judge is None:
        judge = OllamaJudge()

    scores = []
    for text, prompt in zip(completions, prompts):
        think_match = _THINK_RE.search(text)
        answer_match = _ANSWER_RE.search(text)

        if not think_match:
            scores.append(0.0)
            continue

        think_block = think_match.group(1)
        answer = answer_match.group(1) if answer_match else ""

        try:
            score = judge.score(problem=prompt, think_block=think_block, answer=answer)
        except Exception:  # noqa: BLE001 — never crash training on judge failure
            score = 0.5

        scores.append(score)

    # Zero out scores for completions that failed the substance guard
    guards = substance_guard(completions)
    return [s if ok else 0.0 for s, ok in zip(scores, guards)]


def substance_guard(
    completions: list[str],
    min_think_words: int = 20,
    max_bigram_repeat_ratio: float = 0.4,
    **_,
) -> list[bool]:
    """Return True per completion if <think> block passes anti-hacking checks.

    Catches two common reward-hacking patterns:
      1. Empty / trivially short thinking  (e.g. '<think></think><answer>...</answer>')
      2. Repetition loops                  (e.g. 'Let me think. Let me think. Let me think.')
    """
    results = []
    for text in completions:
        think_match = _THINK_RE.search(text)
        if not think_match:
            results.append(False)
            continue

        words = think_match.group(1).split()

        # Guard 1: minimum word count
        if len(words) < min_think_words:
            results.append(False)
            continue

        # Guard 2: bigram repetition ratio
        if len(words) >= 2:
            bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
            unique_ratio = len(set(bigrams)) / len(bigrams)
            if unique_ratio < (1.0 - max_bigram_repeat_ratio):
                results.append(False)
                continue

        results.append(True)
    return results


def length_penalty(
    completions: list[str],
    max_think_tokens: int = 300,
    penalty_per_token: float = 0.001,
    **_,
) -> list[float]:
    """Soft penalty for thinking chains that exceed max_think_tokens words.

    Returns 0.0 (no penalty) when chain is short, negative values otherwise.
    """
    scores = []
    for text in completions:
        think_match = _THINK_RE.search(text)
        if think_match:
            n_words = len(think_match.group(1).split())
            excess = max(0, n_words - max_think_tokens)
            scores.append(-excess * penalty_per_token)
        else:
            scores.append(0.0)
    return scores
