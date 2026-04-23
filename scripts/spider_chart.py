"""Spider (radar) chart summarising A/B/C/D across five dimensions.

All five axes are normalized so "outer = better" within the A-D cohort
(min-max across the four experiments). Source values are printed below the
chart for traceability.

Dimensions:
  1. Peak quality             pass@1_strict
  2. Throughput               tokens/sec (mean, wandb perf/throughput)
  3. Step speed               1 / sec_per_step (wandb perf/time_per_step mean)
  4. CPU-memory efficiency    1 / cpu_memory_peak_gb
  5. Convergence speed        1 / peak_step_within_200
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP_COLOURS = {"A": "#444444", "B": "#1f77b4", "C": "#2ca02c", "D": "#d62728"}
EXP_ORDER = ["A", "B", "C", "D"]
# A collapses onto the center under strict min-max normalization (it's the
# worst cohort member on 4/5 axes). Give A a distinct style below so the
# baseline polygon is visible even when it's small.
STYLE = {
    "A": {"linestyle": ":", "linewidth": 2.6, "fill_alpha": 0.0, "marker": "s"},
    "B": {"linestyle": "-", "linewidth": 2.4, "fill_alpha": 0.13, "marker": "o"},
    "C": {"linestyle": "-", "linewidth": 2.4, "fill_alpha": 0.13, "marker": "o"},
    "D": {"linestyle": "-", "linewidth": 2.4, "fill_alpha": 0.13, "marker": "o"},
}
AXES = [
    "Peak quality",
    "Throughput\n(tok/s)",
    "Step speed",
    "CPU-mem\nefficiency",
    "Convergence\nspeed",
]


def collect(hist_dir: Path, runs_dir: Path, step_cap: int = 200) -> pd.DataFrame:
    rows = []
    for letter in EXP_ORDER:
        h = pd.read_csv(hist_dir / f"{letter}_history.csv")
        h = h[h["training/global_step"].notna()]
        h = h[h["training/global_step"] <= step_cap]
        tokens_per_sec = h["perf/throughput"].mean()
        sec_per_step = h["perf/time_per_step"].mean()
        cpu_mem_max = h["perf/cpu_memory_used_gb"].max()
        # Peak quality + peak step from eval JSONs (exclude imputed)
        exp_key = f"experiment_{letter.lower()}"
        match = next(runs_dir.glob(f"{exp_key}_*"), None)
        peak_strict = float("nan")
        peak_step = step_cap
        if match is not None:
            reals = []
            for p in sorted((match / "evals").glob("eval_global_step_*.json")):
                step = int(p.stem.replace("eval_global_step_", ""))
                if step > step_cap:
                    continue
                d = json.loads(p.read_text())
                if d.get("_imputed"):
                    continue
                reals.append((step, d["pass_at_1_strict"]))
            if reals:
                peak_step, peak_strict = max(reals, key=lambda x: x[1])
        rows.append({
            "exp": letter,
            "peak_strict": peak_strict,
            "tokens_per_sec": tokens_per_sec,
            "sec_per_step": sec_per_step,
            "cpu_mem_max_gb": cpu_mem_max,
            "peak_step": peak_step,
        })
    return pd.DataFrame(rows)


FLOOR = 0.30  # worst-in-cohort sits at this radius so A remains clearly visible


def normalize_higher_better(values: np.ndarray) -> np.ndarray:
    """Min-max normalize so the largest value in the cohort -> 1 and the
    smallest -> FLOOR. A small floor keeps the worst-in-cohort visible as a
    polygon rather than collapsing to the origin."""
    lo, hi = values.min(), values.max()
    if hi == lo:
        return np.full_like(values, (FLOOR + 1.0) / 2, dtype=float)
    return FLOOR + (1.0 - FLOOR) * (values - lo) / (hi - lo)


def build_radii(df: pd.DataFrame) -> pd.DataFrame:
    """Derive the 5 radar axes. Each axis is min-max within the cohort so
    worst exp sits at 0 and best sits at 1."""
    radii = pd.DataFrame(index=df["exp"])
    radii["Peak quality"] = normalize_higher_better(df["peak_strict"].to_numpy())
    radii["Throughput\n(tok/s)"] = normalize_higher_better(df["tokens_per_sec"].to_numpy())
    # Step speed: higher better == lower sec_per_step. Invert before normalizing.
    radii["Step speed"] = normalize_higher_better(1.0 / df["sec_per_step"].to_numpy())
    # CPU-mem efficiency: higher better == lower cpu_mem_max. Invert.
    radii["CPU-mem\nefficiency"] = normalize_higher_better(1.0 / df["cpu_mem_max_gb"].to_numpy())
    # Convergence: higher better == earlier peak. Invert.
    radii["Convergence\nspeed"] = normalize_higher_better(1.0 / df["peak_step"].to_numpy())
    return radii


def plot_spider(radii: pd.DataFrame, raw: pd.DataFrame, out_path: Path) -> None:
    angles = np.linspace(0, 2 * math.pi, len(AXES), endpoint=False).tolist()
    angles += angles[:1]  # close the loop
    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw=dict(polar=True))
    for letter in EXP_ORDER:
        if letter not in radii.index:
            continue
        values = [radii.loc[letter, k] for k in AXES]
        values += values[:1]
        colour = EXP_COLOURS[letter]
        style = STYLE.get(letter, {})
        ax.plot(angles, values, color=colour, label=letter, alpha=0.95,
                linestyle=style.get("linestyle", "-"),
                linewidth=style.get("linewidth", 2.4),
                marker=style.get("marker", "o"), markersize=7,
                markeredgecolor="white", markeredgewidth=1.0)
        fa = style.get("fill_alpha", 0.13)
        if fa > 0:
            ax.fill(angles, values, color=colour, alpha=fa)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(AXES, fontsize=11)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels([""] * 5, fontsize=0)
    ax.set_ylim(0, 1)
    ax.set_rlabel_position(0)
    ax.grid(alpha=0.35)
    ax.set_title("Experiment overview A → D", fontsize=13, pad=24)
    ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.05), fontsize=11, framealpha=0.9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(hist_dir: Path, runs_dir: Path, out_path: Path, step_cap: int) -> None:
    df = collect(hist_dir, runs_dir, step_cap)
    print("Raw values per experiment:")
    print(df.to_string(index=False))
    radii = build_radii(df)
    print("\nNormalized radii (0 = worst in cohort, 1 = best):")
    print(radii.to_string())
    plot_spider(radii, df, out_path)
    print(f"\nWrote spider chart: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--histdir", type=Path, default=Path("runs/_wandb_history"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("figures/fig_spider_abcd.png"))
    ap.add_argument("--max-step", type=int, default=200)
    args = ap.parse_args()
    main(args.histdir, args.runs_dir, args.out, args.max_step)
