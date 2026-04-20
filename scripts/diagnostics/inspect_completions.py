"""Quick sanity check: what does Qwen2.5-Coder-3B produce on our MBPP prompts?

Prints 3 raw completions so we can see: format tags? correct code? syntax errors?
"""
import os
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
import sys
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-Coder-3B-Instruct"
DATA = os.environ.get("MBPP_PATH", "/data/thinking-model-rl/data/mbpp_train.parquet")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda")

df = pd.read_parquet(DATA)
print("Columns:", df.columns.tolist())
print("First row keys:", df.iloc[0].to_dict().keys() if hasattr(df.iloc[0], "to_dict") else "n/a")
sys.stdout.flush()

for i in range(3):
    row = df.iloc[i]
    # prompt is already a formatted chat-template string ending with <think>\n
    text = str(row["prompt"])

    inputs = tok(text, return_tensors="pt").to("cuda")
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

    gt = row.get("reward_model", {})
    if hasattr(gt, "get"):
        gt_str = gt.get("ground_truth", "?")
    else:
        gt_str = str(gt)

    print(f"\n=== Sample {i+1} ===")
    print(f"--- PROMPT (last 500 chars) ---\n...{text[-500:]}")
    print(f"\n--- COMPLETION ---\n{completion}")
    print(f"\n--- GROUND TRUTH TESTS ---\n{gt_str[:300]}")
    print("=" * 80)
    sys.stdout.flush()
