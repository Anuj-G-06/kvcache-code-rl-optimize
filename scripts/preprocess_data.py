#!/usr/bin/env python3
"""Preprocess MBPP into Parquet format for verl.

Replicates the chat-template logic from thinking_rl.data so that verl
receives pre-formatted prompts with the <think> prefill already applied.

Usage:
    python scripts/preprocess_data.py --model Qwen/Qwen2.5-Coder-3B-Instruct \
        --output data/ --split train
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure src/ is importable
_SRC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, os.path.normpath(_SRC_DIR))

import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer

from thinking_rl.data import SYSTEM_PROMPT

# Drop any prompt that would exceed data.max_prompt_length at training time.
# verl's own filter_overlong_prompts is unreliable for validation splits, and
# one MBPP row tokenizes to 1917 tokens — 3.7x the budget — and triggers
# max_tokens=0 in vLLM rollouts.
_MAX_PROMPT_TOKENS = 1024


def preprocess_mbpp(
    model_name: str,
    output_dir: str,
    split: str = "train",
) -> Path:
    """Load MBPP and write a Parquet file.

    verl's RLHFDataset expects ``prompt`` to be a list of chat messages; it
    applies the tokenizer's chat template itself. We return messages in that
    shape. (``model_name`` is unused but kept for CLI back-compat.)

    Parameters
    ----------
    model_name:
        Unused; kept for CLI back-compat.
    output_dir:
        Directory where the Parquet file will be written.
    split:
        Dataset split to process (e.g. "train", "test", "validation").

    Returns
    -------
    Path to the written Parquet file.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    raw = load_dataset("mbpp", split=split)

    dropped = 0
    rows: list[dict] = []
    for example in raw:
        # Include one sample test so the model can infer the target function
        # signature. Without this, the model picks arbitrary names (e.g.
        # `find_first_repeated_character` instead of `first_repeated_char`)
        # and every test fails on NameError.
        sample_test = example["test_list"][0]
        question = (
            f"{example['text']}\n"
            f"Your code should pass this test:\n{sample_test}"
        )
        ground_truth = "\n".join(example["test_list"])

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        templated = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        n_tokens = len(tokenizer(templated)["input_ids"])
        if n_tokens > _MAX_PROMPT_TOKENS:
            dropped += 1
            continue

        rows.append({
            "data_source": "mbpp",
            "prompt": messages,
            "reward_model": {"ground_truth": ground_truth},
        })

    df = pd.DataFrame(rows)
    if dropped:
        print(f"Dropped {dropped} rows longer than {_MAX_PROMPT_TOKENS} tokens")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    parquet_path = out_path / f"mbpp_{split}.parquet"
    df.to_parquet(parquet_path, index=False)

    print(f"Wrote {len(df)} rows to {parquet_path}")
    return parquet_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess MBPP into Parquet for verl.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen2.5-Coder-3B-Instruct",
        help="HuggingFace model name (for tokenizer / chat template).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/",
        help="Output directory for the Parquet file.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="MBPP split to preprocess.",
    )
    args = parser.parse_args()
    preprocess_mbpp(args.model, args.output, args.split)


if __name__ == "__main__":
    main()
