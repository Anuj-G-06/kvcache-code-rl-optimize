"""Tests for attention_probe module."""
from __future__ import annotations

import torch
from thinking_rl.attention_probe import top_k_heavy_hitters


def test_identifies_heavy_token():
    """Position 2 gets most attention — should be top-1 heavy hitter."""
    attn = torch.zeros(5, 5)
    attn[:, 2] = 0.8  # every query attends heavily to position 2
    heavy = top_k_heavy_hitters(attn, k=1)
    assert heavy[0] == 2


def test_top_k_returns_k_items():
    """Should return exactly k items."""
    attn = torch.rand(10, 10)
    heavy = top_k_heavy_hitters(attn, k=3)
    assert len(heavy) == 3


def test_top_k_sorted_by_attention_mass():
    """Results should be sorted by descending total attention received."""
    attn = torch.zeros(5, 5)
    attn[:, 0] = 0.1
    attn[:, 1] = 0.5
    attn[:, 2] = 0.9
    heavy = top_k_heavy_hitters(attn, k=3)
    assert heavy[0] == 2  # highest
    assert heavy[1] == 1
    assert heavy[2] == 0  # lowest
