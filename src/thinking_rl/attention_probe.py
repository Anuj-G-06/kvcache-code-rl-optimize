"""Sampled attention-pattern capture for interpretability.

At probe checkpoints, captures which token positions receive the
most attention ("heavy hitters"). Writes per-layer heavy-hitter
positions to a JSONL file for analysis of code structural tokens
(function signatures, imports, assertions) vs general tokens.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch


def top_k_heavy_hitters(attention: torch.Tensor, k: int = 10) -> list[int]:
    """Given attention weights [seq, seq], return top-k most-attended positions.

    Sums attention received across all query positions (column sums),
    returns the k positions with highest total attention mass, sorted
    descending.
    """
    col_sums = attention.sum(dim=0)
    topk = col_sums.topk(min(k, len(col_sums)))
    return topk.indices.tolist()


def capture_probe(
    model,
    tokenizer,
    prompts: list[str],
    step: int,
    out_path: Path,
) -> None:
    """Run forward pass with output_attentions=True, save heavy-hitters per layer.

    Writes one JSONL line per prompt to out_path (append mode).
    Each line contains per-layer top-10 heavy-hitter positions.

    This is expensive (full forward with attention output) — call only at
    probe checkpoints (e.g. every 200 steps).
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for prompt in prompts:
            ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
            ids = {k: v.to(model.device) for k, v in ids.items()}
            with torch.no_grad():
                outputs = model(**ids, output_attentions=True)

            per_layer_heavy = []
            for layer_attn in outputs.attentions:
                # layer_attn: [batch, heads, seq, seq]
                avg_over_heads = layer_attn[0].mean(dim=0)  # [seq, seq]
                per_layer_heavy.append(top_k_heavy_hitters(avg_over_heads, k=10))

            row = {
                "step": step,
                "prompt_preview": prompt[:200],
                "seq_len": ids["input_ids"].shape[1],
                "n_layers": len(outputs.attentions),
                "heavy_hitters_per_layer": per_layer_heavy,
            }
            f.write(json.dumps(row) + "\n")
