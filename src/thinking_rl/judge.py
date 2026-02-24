"""Ollama-based judge for scoring code reasoning / thought trajectory quality.

The judge reads the <think> block and scores it on four dimensions:
  - algorithm_choice : did the model pick the right algorithm/data structure?
  - edge_cases       : did it reason about edge cases and boundary conditions?
  - complexity       : did it consider time/space complexity or efficiency?
  - verification     : did it trace through examples or mentally test the logic?

Each dimension is 0-10; the final score is their mean normalised to 0-1.

Responses are cached by (completion hash) so the judge is never called twice
for the same output — important when GRPO generates the same completion in
multiple groups.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from functools import lru_cache

import requests


_JUDGE_SYSTEM = (
    "You are an expert evaluator of programming reasoning quality. "
    "You read a model's step-by-step thinking chain before it writes code and score it honestly. "
    "Respond ONLY with a JSON object — no explanation, no markdown."
)

_JUDGE_USER_TEMPLATE = """\
Problem:
{problem}

Model's thinking:
{think_block}

Model's code:
{answer}

Score the thinking chain on each dimension from 0 to 10:
- algorithm_choice: Did the model identify the right algorithm or data structure for the problem?
- edge_cases: Did it reason about edge cases, boundary conditions, or failure modes?
- complexity: Did it consider time/space complexity or efficiency tradeoffs?
- verification: Did it trace through an example or mentally test its logic before writing code?

Reply with exactly this JSON and nothing else:
{{"algorithm_choice": <int>, "edge_cases": <int>, "complexity": <int>, "verification": <int>}}"""

_FALLBACK_SCORE = {"algorithm_choice": 5, "edge_cases": 5, "complexity": 5, "verification": 5}


class OllamaJudge:
    """Calls a local Ollama model to score thinking quality."""

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        base_url: str = "http://localhost:11434",
        timeout: int = 60,
        max_retries: int = 2,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._cache: dict[str, float] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score(self, problem: str, think_block: str, answer: str) -> float:
        """Return a reflection quality score in [0, 1]."""
        key = _cache_key(problem, think_block, answer)
        if key in self._cache:
            return self._cache[key]

        prompt = _JUDGE_USER_TEMPLATE.format(
            problem=problem.strip(),
            think_block=think_block.strip()[:1500],  # cap to avoid huge prompts
            answer=answer.strip()[:200],
        )

        raw = self._call_ollama(prompt)
        scores = _parse_scores(raw)
        result = _normalise(scores)

        self._cache[key] = result
        return result

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _call_ollama(self, user_prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": _JUDGE_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.0},  # deterministic scoring
        }
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                    timeout=self.timeout,
                )
                resp.raise_for_status()
                return resp.json()["message"]["content"]
            except Exception as exc:  # noqa: BLE001
                if attempt == self.max_retries:
                    return ""  # fall back to neutral score
                time.sleep(1)
        return ""


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _cache_key(*parts: str) -> str:
    return hashlib.md5("".join(parts).encode()).hexdigest()


def _parse_scores(text: str) -> dict[str, float]:
    """Extract JSON scores from judge output; fall back to neutral on failure."""
    # Strip markdown fences if present
    text = re.sub(r"```[a-z]*", "", text).strip()
    try:
        data = json.loads(text)
        return {k: float(data.get(k, 5)) for k in _FALLBACK_SCORE}
    except (json.JSONDecodeError, ValueError):
        # Try to extract numbers even from malformed JSON
        nums = re.findall(r'"?\w+"?\s*:\s*(\d+)', text)
        if len(nums) == 4:
            keys = list(_FALLBACK_SCORE.keys())
            return {keys[i]: float(nums[i]) for i in range(4)}
        return dict(_FALLBACK_SCORE)


def _normalise(scores: dict[str, float]) -> float:
    """Mean of all dimensions, scaled from [0, 10] → [0, 1]."""
    return sum(scores.values()) / (len(scores) * 10.0)
