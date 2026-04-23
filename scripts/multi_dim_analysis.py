"""Multi-dimensional comparison of A/B/C/D runs from wandb history CSVs.

Produces:
  - figures/fig_multidim_grid.png  (9-panel grid)
  - results/multidim_summary.csv                    (one row per experiment)

All metrics capped at training step <= MAX_STEP for apples-to-apples.

Dimensions covered:
  1. quality — val-core/mbpp/acc/mean@1 (composite reward trajectory)
  2. memory — perf/max_memory_allocated_gb
  3. throughput — perf/time_per_step (s/step)
  4. gen time — timing_s/gen (rollout wall per step)
  5. weight sync — timing_s/update_weights
  6. actor update — timing_s/update_actor
  7. policy dynamics — actor/entropy
  8. policy drift — actor/kl_loss
  9. response length — response_length/mean
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

EXP_COLOURS = {"A": "#444444", "B": "#1f77b4", "C": "#2ca02c", "D": "#d62728"}
EXP_ORDER = ["A", "B", "C", "D"]

# (wandb_key, title, ylabel, force_log, slug, plot_type, agg)
# plot_type:
#   "bar_mean" — one bar per exp, averaged across all training steps
#   "bar_max"  — one bar per exp, peak across training
#   "line"     — per-step trajectory
#   "line_sparse" — sparse markers (for val metrics logged every N steps)
PANELS = [
    # Rich bar charts: averages/peaks that tell a clear story
    ("perf/time_per_step",            "Seconds per step (mean)",          "s",     False, "sec_per_step",   "bar_mean"),
    ("timing_s/gen",                  "Rollout generation time (mean)",   "s",     False, "timing_gen",     "bar_mean"),
    ("perf/throughput",               "Throughput (mean tokens/sec)",     "tok/s", False, "tokens_per_sec", "bar_mean"),
    ("perf/cpu_memory_used_gb",       "CPU memory peak",                  "GB",    False, "cpu_mem",        "bar_max"),
    # Rich line charts: dynamics that differ across experiments
    ("val-core/mbpp/acc/mean@1",      "Composite val reward over training", "val acc", False, "val_acc",   "line_sparse"),
    ("actor/kl_loss",                 "Actor KL loss (drift from ref)",   "",      False, "kl_loss",        "line"),
]


def load_history(histdir: Path, max_step: int) -> dict[str, pd.DataFrame]:
    runs = {}
    for letter in EXP_ORDER:
        path = histdir / f"{letter}_history.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[df["training/global_step"].notna()]
        df = df[df["training/global_step"] <= max_step].reset_index(drop=True)
        runs[letter] = df
    return runs


def summarize(runs: dict[str, pd.DataFrame], out_csv: Path) -> pd.DataFrame:
    rows = []
    for letter, df in runs.items():
        row = {"exp": letter, "n_steps_observed": len(df)}
        # memory
        if "perf/max_memory_allocated_gb" in df:
            row["mem_alloc_mean_gb"] = df["perf/max_memory_allocated_gb"].mean()
            row["mem_alloc_max_gb"] = df["perf/max_memory_allocated_gb"].max()
        if "perf/max_memory_reserved_gb" in df:
            row["mem_reserved_max_gb"] = df["perf/max_memory_reserved_gb"].max()
        if "perf/cpu_memory_used_gb" in df:
            row["cpu_mem_max_gb"] = df["perf/cpu_memory_used_gb"].max()
        # timing
        if "perf/time_per_step" in df:
            row["sec_per_step_mean"] = df["perf/time_per_step"].mean()
            row["sec_per_step_median"] = df["perf/time_per_step"].median()
        for key, label in [("timing_s/gen", "gen"), ("timing_s/update_weights", "upd_wt"),
                           ("timing_s/update_actor", "upd_actor"), ("timing_s/ref", "ref")]:
            if key in df:
                row[f"{label}_s_mean"] = df[key].mean()
        # dynamics
        if "actor/entropy" in df:
            row["entropy_start"] = df["actor/entropy"].iloc[:5].mean()
            row["entropy_end"] = df["actor/entropy"].iloc[-5:].mean()
        if "actor/kl_loss" in df:
            row["kl_loss_mean"] = df["actor/kl_loss"].mean()
        if "actor/grad_norm" in df:
            row["grad_norm_mean"] = df["actor/grad_norm"].mean()
        # response length
        if "response_length/mean" in df:
            row["resp_len_start"] = df["response_length/mean"].iloc[:5].mean()
            row["resp_len_end"] = df["response_length/mean"].iloc[-5:].mean()
        if "response_length/clip_ratio" in df:
            row["clip_ratio_mean"] = df["response_length/clip_ratio"].mean()
        # throughput
        if "perf/throughput" in df:
            row["tokens_per_sec_mean"] = df["perf/throughput"].mean()
        # val
        val_col = "val-core/mbpp/acc/mean@1"
        if val_col in df:
            vals = df[val_col].dropna()
            if len(vals):
                row["val_peak"] = vals.max()
                row["val_final"] = vals.iloc[-1]
                row["val_steps_logged"] = len(vals)
        rows.append(row)
    summary = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)
    return summary


SMOOTH_WINDOW = 11  # rolling median window for noisy timing/memory metrics
# Metrics that log sparsely (only at test_freq or similar) — skip smoothing, use markers
SPARSE_METRICS = {"val-core/mbpp/acc/mean@1"}


def _plot_line(ax, runs, key, title, ylabel, force_log, max_step, sparse):
    drew = False
    for letter in EXP_ORDER:
        if letter not in runs or key not in runs[letter].columns:
            continue
        df = runs[letter]
        xs = df["training/global_step"]
        ys = df[key]
        mask = ys.notna() & xs.notna()
        if not mask.any():
            continue
        x = xs[mask].to_numpy()
        y = ys[mask].to_numpy()
        colour = EXP_COLOURS[letter]
        if sparse:
            ax.plot(x, y, marker="o", linewidth=1.8, markersize=6,
                    label=letter, color=colour, alpha=0.95)
        else:
            ax.plot(x, y, linewidth=0.5, color=colour, alpha=0.25)
            if len(y) >= SMOOTH_WINDOW:
                smoothed = pd.Series(y).rolling(SMOOTH_WINDOW, center=True,
                                                 min_periods=1).median().to_numpy()
                ax.plot(x, smoothed, linewidth=1.8, color=colour,
                        label=letter, alpha=0.95)
            else:
                ax.plot(x, y, linewidth=1.6, color=colour,
                        label=letter, alpha=0.9)
        drew = True
    ax.set_title(title, fontsize=12)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10)
    if force_log:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.25)
    ax.tick_params(labelsize=9)
    ax.set_xlim(0, max_step)
    ax.set_xlabel("Training step", fontsize=10)
    return drew


def _plot_bar(ax, runs, key, title, ylabel, agg: str):
    letters, values, colours = [], [], []
    for letter in EXP_ORDER:
        if letter not in runs or key not in runs[letter].columns:
            continue
        ys = runs[letter][key].dropna()
        if ys.empty:
            continue
        if agg == "bar_mean":
            v = float(ys.mean())
        elif agg == "bar_max":
            v = float(ys.max())
        else:
            v = float(ys.mean())
        letters.append(letter)
        values.append(v)
        colours.append(EXP_COLOURS[letter])
    if not letters:
        return False
    bars = ax.bar(letters, values, color=colours, alpha=0.85, edgecolor="black", linewidth=0.5)
    for bar, v in zip(bars, values):
        fmt = f"{v:.1f}" if v >= 10 else f"{v:.2f}"
        ax.text(bar.get_x() + bar.get_width() / 2, v, fmt,
                ha="center", va="bottom", fontsize=10)
    ax.set_title(title, fontsize=12)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_ylim(0, max(values) * 1.15)
    ax.tick_params(labelsize=10)
    ax.set_xlabel("Experiment", fontsize=10)
    return True


def plot_individual(runs: dict[str, pd.DataFrame], out_dir: Path, max_step: int) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for key, title, ylabel, force_log, slug, plot_type in PANELS:
        fig, ax = plt.subplots(figsize=(7, 4.3))
        if plot_type.startswith("bar"):
            drew = _plot_bar(ax, runs, key, title, ylabel, plot_type)
        else:
            sparse = plot_type == "line_sparse"
            drew = _plot_line(ax, runs, key, title, ylabel, force_log, max_step, sparse)
            if drew:
                ax.legend(loc="best", fontsize=10, framealpha=0.9)
        if not drew:
            plt.close(fig)
            continue
        fig.tight_layout()
        fig.savefig(out_dir / f"fig_dim_{slug}.png", dpi=160)
        plt.close(fig)
        count += 1
    return count


# Grid plot removed — individual charts under figures/multidim
# are the sole output.


def main(histdir: Path, individual_dir: Path,
         summary_csv: Path, max_step: int) -> None:
    runs = load_history(histdir, max_step)
    if not runs:
        raise SystemExit(f"No CSVs found in {histdir}")
    n_individual = plot_individual(runs, individual_dir, max_step)
    summary = summarize(runs, summary_csv)
    print(f"Wrote {n_individual} individual figures to: {individual_dir}")
    print(f"Wrote summary: {summary_csv}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--histdir", type=Path, default=Path("runs/_wandb_history"))
    ap.add_argument("--individual-dir", type=Path,
                    default=Path("figures/multidim"))
    ap.add_argument("--summary", type=Path, default=Path("results/multidim_summary.csv"))
    ap.add_argument("--max-step", type=int, default=200)
    args = ap.parse_args()
    main(args.histdir, args.individual_dir, args.summary, args.max_step)
