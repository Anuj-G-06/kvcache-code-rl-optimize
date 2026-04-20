"""Debug: run reward fn on the exact strings verl passes during training.

Load the model, generate a completion on one MBPP prompt (same way vLLM would),
and score it with thinking_reward_function. Print everything.
"""
import os
import sys
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

_ROOT = "/data/thinking-model-rl"
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "reward"))

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from thinking_reward import thinking_reward_function
from thinking_rl.rewards import (
    _THINK_RE,
    _ANSWER_RE,
    _extract_code,
    format_reward,
    correctness_reward,
    length_penalty,
)

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")

df = pd.read_parquet(os.path.join(_ROOT, "data/mbpp_train.parquet"))

# Find a row where model is likely to produce correct code
for i in range(5):
    row = df.iloc[i]
    prompt = str(row["prompt"])
    gt = row["reward_model"]["ground_truth"]

    inputs = tok(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            pad_token_id=tok.eos_token_id,
        )
    completion = tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

    think_match = _THINK_RE.search(completion)
    answer_match = _ANSWER_RE.search(completion)
    code = _extract_code(completion)

    fmt = format_reward([completion])[0]
    cor = correctness_reward([completion], ground_truths=[gt])[0]
    lp = length_penalty([completion])[0]
    total = thinking_reward_function("mbpp", completion, gt)

    print(f"\n===== Sample {i+1} =====")
    print(f"THINK_RE match: {bool(think_match)}")
    print(f"ANSWER_RE match: {bool(answer_match)} (content: {bool(answer_match and answer_match.group(1).strip())})")
    print(f"Extractable code: {bool(code)}")
    print(f"Format score: {fmt:.4f}")
    print(f"Correctness score: {cor:.4f}")
    print(f"Length penalty: {lp:.4f}")
    print(f"TOTAL reward: {total:.4f}")
    print(f"--- Completion (first 200 chars) ---")
    print(repr(completion[:200]))
    print(f"--- Completion (last 200 chars) ---")
    print(repr(completion[-200:]))
    if code:
        print(f"--- Extracted code (first 200 chars) ---")
        print(code[:200])
    print(f"--- Ground truth ---")
    print(gt[:200])
    sys.stdout.flush()
