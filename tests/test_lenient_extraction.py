"""Tests for lenient code extraction — must handle formats models actually produce."""
from __future__ import annotations

from thinking_rl.rewards import _extract_code


def test_extract_from_answer_tag():
    text = "<think>thought</think><answer>\ndef add(a,b):\n    return a+b\n</answer>"
    code = _extract_code(text)
    assert code is not None
    assert "def add" in code


def test_extract_from_markdown_fence_no_tags():
    """Model outputs markdown fence, no <answer> tag — should still extract."""
    text = "Here's the solution:\n```python\ndef add(a,b):\n    return a+b\n```"
    code = _extract_code(text)
    assert code is not None
    assert "def add" in code


def test_extract_from_bare_def():
    """Model just writes a function definition with no wrapper — should extract."""
    text = "def add(a, b):\n    return a + b"
    code = _extract_code(text)
    assert code is not None
    assert "def add" in code


def test_extract_prefers_answer_tag_over_markdown():
    """If both present, <answer> content wins."""
    text = (
        "```python\ndef wrong(): pass\n```\n"
        "<answer>\ndef right(): return 1\n</answer>"
    )
    code = _extract_code(text)
    assert "def right" in code
    assert "def wrong" not in code


def test_extract_returns_none_on_no_code():
    text = "I don't know how to solve this."
    code = _extract_code(text)
    assert code is None


def test_answer_tag_wrapping_markdown_fence():
    """System prompt asks for <answer>...</answer> containing a markdown fence.
    Strategy 1 should extract and strip the inner fence."""
    text = (
        "<think>reasoning</think>"
        "<answer>\n```python\ndef foo():\n    return 42\n```\n</answer>"
    )
    code = _extract_code(text)
    assert code is not None
    assert "def foo" in code
    assert "```" not in code, f"Fences should be stripped, got: {code!r}"
