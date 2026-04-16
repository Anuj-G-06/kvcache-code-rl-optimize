"""Tests for scripts/preprocess_data.py.

Verifies that MBPP preprocessing produces a valid Parquet file with the
expected schema, prompt formatting, and row count.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest
from datasets import load_dataset

from thinking_rl.data import SYSTEM_PROMPT

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# The default model used in CI — small enough to download quickly.
MODEL_NAME = os.environ.get("TEST_MODEL", "Qwen/Qwen2.5-3B-Instruct")

# Use the smallest MBPP split to keep tests fast.
SPLIT = "test"


@pytest.fixture(scope="module")
def parquet_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Run the preprocessor once and return the path to the Parquet file."""
    # Import here so collection works even if deps are missing.
    from scripts.preprocess_data import preprocess_mbpp

    out_dir = tmp_path_factory.mktemp("mbpp_out")
    return preprocess_mbpp(MODEL_NAME, str(out_dir), SPLIT)


@pytest.fixture(scope="module")
def df(parquet_path: Path) -> pd.DataFrame:
    """Load the generated Parquet as a DataFrame."""
    return pd.read_parquet(parquet_path)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestParquetCreation:
    """The Parquet file must exist and have the right schema."""

    def test_file_exists(self, parquet_path: Path) -> None:
        assert parquet_path.exists(), "Parquet file was not created"

    def test_columns(self, df: pd.DataFrame) -> None:
        assert "data_source" in df.columns
        assert "prompt" in df.columns
        assert "reward_model" in df.columns


class TestPromptFormatting:
    """Every prompt must include the system message and <think> prefill."""

    def test_contains_system_prompt_fragment(self, df: pd.DataFrame) -> None:
        # Check a distinctive phrase from SYSTEM_PROMPT.
        fragment = "expert Python programmer"
        for prompt in df["prompt"]:
            assert fragment in prompt, (
                f"System prompt fragment missing from prompt:\n{prompt[:200]}"
            )

    def test_ends_with_think_prefill(self, df: pd.DataFrame) -> None:
        for prompt in df["prompt"]:
            assert prompt.rstrip().endswith("<think>"), (
                f"Prompt does not end with <think> prefill:\n{prompt[-100:]}"
            )

    def test_think_newline(self, df: pd.DataFrame) -> None:
        """The prefill should be '<think>\\n' (with trailing newline)."""
        for prompt in df["prompt"]:
            assert "<think>\n" in prompt


class TestGroundTruth:
    """ground_truth must be non-empty and contain assertion statements."""

    def test_non_empty(self, df: pd.DataFrame) -> None:
        for rm in df["reward_model"]:
            gt = rm["ground_truth"]
            assert len(gt.strip()) > 0, "ground_truth is empty"

    def test_contains_assert(self, df: pd.DataFrame) -> None:
        for rm in df["reward_model"]:
            gt = rm["ground_truth"]
            assert "assert" in gt, (
                f"ground_truth should contain assert statements: {gt[:120]}"
            )


class TestRowCount:
    """Row count must match the upstream MBPP split size."""

    def test_row_count_matches_mbpp(self, df: pd.DataFrame) -> None:
        expected = len(load_dataset("mbpp", split=SPLIT))
        assert len(df) == expected, (
            f"Row count mismatch: got {len(df)}, expected {expected}"
        )
