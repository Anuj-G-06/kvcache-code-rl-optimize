"""Produce the four poster figures from results/summary.csv.

Figures:
  1. fig_throughput.png     — bar chart, s/step per experiment (lower = better)
  2. fig_quality.png        — bar chart, strict pass@1 per experiment
  3. fig_pareto.png         — scatter, throughput vs. quality, Pareto frontier
  4. fig_reward_curves.png  — line chart, strict pass@1 per checkpoint per experiment
                              (reads per-checkpoint eval JSONs if available)

Usage:
    python scripts/generate_figures.py \\
        --summary results/summary.csv \\
        --out figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import pandas as pd

EXP_ORDER = ["experiment_a", "experiment_b", "experiment_c", "experiment_d", "experiment_e", "experiment_f"]
EXP_SHORT = {"experiment_a": "A", "experiment_b": "B", "experiment_c": "C", "experiment_d": "D", "experiment_e": "E", "experiment_f": "F"}
# Canonical per-experiment colours — must match scripts/multi_dim_analysis.py so
# readers can follow a single experiment across every figure in the paper.
EXP_COLOURS = {"A": "#444444", "B": "#1f77b4", "C": "#2ca02c", "D": "#d62728",
               "E": "#9467bd", "F": "#ff7f0e"}


def _colour_for(experiment: str) -> str:
    return EXP_COLOURS.get(EXP_SHORT.get(experiment, experiment), "#888888")


def _ordered(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["__order__"] = df["experiment"].map(lambda e: EXP_ORDER.index(e) if e in EXP_ORDER else 99)
    df = df.sort_values(["__order__", "run_id"]).drop(columns="__order__")
    return df


def _plottable(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows we can't plot meaningfully (steps missing or zero)."""
    df = df[df["steps"].fillna(0) > 0]
    return df


def _sec_per_step(df: pd.DataFrame) -> pd.Series:
    """Prefer wandb per-step mean; fall back to amortized wall/steps."""
    if "sec_per_step" in df.columns and df["sec_per_step"].notna().all():
        return df["sec_per_step"]
    return df["wall_seconds"] / df["steps"]


def fig_throughput(df: pd.DataFrame, out: Path) -> None:
    df = _ordered(df)
    df = _plottable(df)
    sec_per_step = _sec_per_step(df)
    labels = [EXP_SHORT.get(e, e) for e in df["experiment"]]
    colours = [_colour_for(e) for e in df["experiment"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, sec_per_step, color=colours, edgecolor="black", linewidth=0.5, alpha=0.88)
    ax.set_ylabel("Seconds per step (lower = better)")
    ax.set_title("Rollout throughput")
    for i, v in enumerate(sec_per_step):
        if pd.notna(v):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_quality(df: pd.DataFrame, out: Path) -> None:
    df = _ordered(df)
    df = _plottable(df)
    labels = [EXP_SHORT.get(e, e) for e in df["experiment"]]
    colours = [_colour_for(e) for e in df["experiment"]]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, df["best_strict_pass_at_1"], color=colours,
           edgecolor="black", linewidth=0.5, alpha=0.88)
    ax.set_ylabel("MBPP strict pass@1 (higher = better)")
    ax.set_ylim(0, 1)
    ax.set_title("Post-RL quality")
    for i, v in enumerate(df["best_strict_pass_at_1"]):
        if pd.notna(v):
            ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_pareto(df: pd.DataFrame, out: Path) -> None:
    df = _ordered(df)
    df = _plottable(df)
    sec_per_step = _sec_per_step(df)
    fig, ax = plt.subplots(figsize=(6, 4))
    for x, y, exp in zip(sec_per_step, df["best_strict_pass_at_1"], df["experiment"]):
        colour = _colour_for(exp)
        label = EXP_SHORT.get(exp, exp)
        ax.scatter([x], [y], s=140, color=colour, edgecolor="black", linewidth=0.6,
                   zorder=3)
        ax.annotate(label, (x, y), xytext=(7, 5), textcoords="offset points",
                    fontsize=11, fontweight="bold", color=colour)
    ax.set_xlabel("Seconds per step (lower = better)")
    ax.set_ylabel("Strict pass@1 (higher = better)")
    ax.set_title("Throughput x quality")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def fig_reward_curves(df: pd.DataFrame, out: Path, runs_dir: Path | None = None,
                      max_step: int | None = None) -> None:
    """Per-checkpoint strict pass@1. Reads evals/eval_global_step_*.json from runs_dir.

    If runs_dir is not provided or no eval JSONs are found, draws a single-point
    chart using best_strict_pass_at_1 from the summary so the figure still lands.

    max_step caps the x-axis so experiments with different training budgets can
    be compared apples-to-apples at a shared observation window.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    df = _ordered(df)
    df = _plottable(df)

    # Baseline strict pass@1 shared across all experiments (same base model).
    # Prefer any eval_base.json present under runs_dir; fall back to None.
    baseline = None
    if runs_dir is not None and runs_dir.exists():
        for p in runs_dir.glob("*/evals/eval_base.json"):
            try:
                baseline = json.loads(p.read_text(encoding="utf-8")).get("pass_at_1_strict")
                if baseline is not None:
                    break
            except json.JSONDecodeError:
                continue

    if runs_dir is not None and runs_dir.exists():
        for _, row in df.iterrows():
            run_key = f"{row['experiment']}_{row['run_id']}"
            eval_dir = runs_dir / run_key / "evals"
            if not eval_dir.is_dir():
                continue
            real_pts = []
            imputed_pts = []
            # Anchor every curve at step 0 with the shared base-model eval.
            if baseline is not None:
                real_pts.append((0, baseline))
            for p in sorted(eval_dir.glob("eval_global_step_*.json")):
                step_str = p.stem.replace("eval_global_step_", "")
                try:
                    step = int(step_str)
                    data = json.loads(p.read_text(encoding="utf-8"))
                except (ValueError, json.JSONDecodeError):
                    continue
                if max_step is not None and step > max_step:
                    continue
                pt = (step, data.get("pass_at_1_strict", float("nan")))
                if data.get("_imputed"):
                    imputed_pts.append(pt)
                else:
                    real_pts.append(pt)
            all_pts = sorted(real_pts + imputed_pts)
            if all_pts:
                xs_all, ys_all = zip(*all_pts)
                colour = _colour_for(row["experiment"])
                ax.plot(xs_all, ys_all, linestyle="-", alpha=0.9, color=colour,
                        label=EXP_SHORT.get(row["experiment"], row["experiment"]))
                if real_pts:
                    xs_r, ys_r = zip(*sorted(real_pts))
                    ax.scatter(xs_r, ys_r, marker="o", s=42, color=colour, zorder=3,
                               edgecolors="white", linewidths=0.8)
                if imputed_pts:
                    xs_i, ys_i = zip(*sorted(imputed_pts))
                    ax.scatter(xs_i, ys_i, marker="x", s=36, color=colour, zorder=3,
                               linewidths=1.2, alpha=0.7)
        if baseline is not None:
            ax.axhline(baseline, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
            ax.text(0, baseline, f" base {baseline:.3f}", color="grey", fontsize=8,
                    va="bottom", ha="left")
        ax.set_xlabel("Training step")
        ax.text(0.99, 0.02, "o = measured   x = linear interp",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=7, color="grey")
    else:
        ax.bar([EXP_SHORT.get(e, e) for e in df["experiment"]], df["best_strict_pass_at_1"])
        ax.set_xlabel("Experiment")
    ax.set_ylabel("Strict pass@1 (held-out MBPP test)")
    ax.set_title("Quality over training")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main(summary_csv: Path, out_dir: Path, runs_dir: Path | None = None,
         max_step: int | None = None) -> None:
    df = pd.read_csv(summary_csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_throughput(df, out_dir / "fig_throughput.png")
    fig_quality(df, out_dir / "fig_quality.png")
    fig_pareto(df, out_dir / "fig_pareto.png")
    fig_reward_curves(df, out_dir / "fig_reward_curves.png", runs_dir=runs_dir, max_step=max_step)
    print(f"Wrote 4 figures to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", dest="summary_csv", type=Path, required=True)
    ap.add_argument("--out", dest="out_dir", type=Path, required=True)
    ap.add_argument("--runs-dir", type=Path, default=None,
                    help="Optional: dir of run folders for per-checkpoint reward curves")
    ap.add_argument("--max-step", type=int, default=None,
                    help="Optional: cap reward-curves x-axis at this training step")
    args = ap.parse_args()
    main(summary_csv=args.summary_csv, out_dir=args.out_dir, runs_dir=args.runs_dir,
         max_step=args.max_step)
