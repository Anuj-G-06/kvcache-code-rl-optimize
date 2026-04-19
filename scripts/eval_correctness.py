"""Post-hoc pure-correctness eval for verl LoRA checkpoints (vLLM-batched).

Uses vLLM's offline inference with LoRA adapters for fast batched greedy decode.
Evaluates one or more checkpoints against the held-out MBPP test set and
reports pass@1 using the correctness_reward function (fraction of assertions
passing). Complements verl's val-core/mbpp/acc metric, which is the *composite*
reward (0.1*format + 0.9*correctness) and therefore not directly comparable to
the standard MBPP pass@1 number.

Usage:
    python scripts/eval_correctness.py \\
        --checkpoints A/global_step_200 A/global_step_500 \\
        --val-parquet data/mbpp_test.parquet \\
        --out-dir results/experiment_a \\
        [--base-only]        # also eval the base model (no LoRA)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from thinking_rl.rewards import (
    _ANSWER_RE,
    _THINK_RE,
    _extract_code,
    correctness_reward,
)

BASE_MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"


def score_completions(completions: list[str], ground_truths: list[str]) -> dict:
    n = len(completions)
    correctness = correctness_reward(completions, ground_truths=ground_truths)
    answer_tag = [int(bool(_ANSWER_RE.search(c))) for c in completions]
    think_block = [int(bool(_THINK_RE.search(c))) for c in completions]
    code = [int(_extract_code(c) is not None) for c in completions]
    return {
        "n_prompts": n,
        "mean_correctness_fraction": sum(correctness) / n,
        "pass_at_1_strict": sum(1 for c in correctness if c >= 0.999) / n,
        "answer_tag_rate": sum(answer_tag) / n,
        "think_block_rate": sum(think_block) / n,
        "extractable_code_rate": sum(code) / n,
    }


def build_prompts(tok: AutoTokenizer, df: pd.DataFrame) -> list[str]:
    prompts = []
    for _, row in df.iterrows():
        messages = [{"role": m["role"], "content": m["content"]} for m in row["prompt"]]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompts.append(text)
    return prompts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="*", default=[], help="Each is a verl checkpoint dir")
    ap.add_argument("--val-parquet", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-prompt-length", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--gpu-mem-util", type=float, default=0.45)
    ap.add_argument("--base-only", action="store_true", help="Eval base model only (no LoRA)")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    df = pd.read_parquet(args.val_parquet)
    if args.limit:
        df = df.head(args.limit)
    prompts = build_prompts(tok, df)
    ground_truths = [row["reward_model"]["ground_truth"] for _, row in df.iterrows()]
    n = len(prompts)
    print(f"Loaded {n} prompts")

    enable_lora = not args.base_only and len(args.checkpoints) > 0
    llm = LLM(
        model=BASE_MODEL,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem_util,
        enable_lora=enable_lora,
        max_lora_rank=16,
        max_model_len=args.max_prompt_length + args.max_new_tokens,
    )
    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=args.max_new_tokens,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: list[tuple[str, LoRARequest | None]] = []
    if args.base_only or not args.checkpoints:
        runs.append(("base", None))
    for i, ckpt in enumerate(args.checkpoints):
        adapter = Path(ckpt) / "actor" / "lora_adapter"
        if not adapter.exists():
            print(f"WARNING: no adapter at {adapter}, skipping")
            continue
        runs.append((Path(ckpt).name, LoRARequest(f"adapter_{i}", i + 1, str(adapter))))

    for name, lora_req in runs:
        print(f"\n=== Evaluating {name} ===")
        t0 = time.time()
        outputs = llm.generate(prompts, sp, lora_request=lora_req)
        completions = [o.outputs[0].text for o in outputs]
        response_tokens = [len(o.outputs[0].token_ids) for o in outputs]
        elapsed = time.time() - t0

        metrics = score_completions(completions, ground_truths)
        metrics.update({
            "checkpoint": name,
            "mean_response_tokens": sum(response_tokens) / n,
            "wall_seconds": elapsed,
        })
        out_path = out_dir / f"eval_{name}.json"
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)
        print(json.dumps(metrics, indent=2))
        print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
