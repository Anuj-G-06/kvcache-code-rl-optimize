from pathlib import Path

import pandas as pd

from scripts import generate_figures


def _sample_summary() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "experiment": "experiment_a",
                "run_id": "20260419T055454Z",
                "best_strict_pass_at_1": 0.6012,
                "best_mean_correctness": 0.6647,
                "wall_seconds": 17 * 3600,
                "steps": 500,
            },
            {
                "experiment": "experiment_b",
                "run_id": "20260419T184700Z",
                "best_strict_pass_at_1": 0.6032,
                "best_mean_correctness": 0.6693,
                "wall_seconds": 6.3 * 3600,
                "steps": 500,
            },
        ]
    )


def test_generates_four_figures(tmp_path):
    summary = tmp_path / "summary.csv"
    _sample_summary().to_csv(summary, index=False)
    out_dir = tmp_path / "figures"
    generate_figures.main(summary_csv=summary, out_dir=out_dir)

    assert (out_dir / "fig_throughput.png").exists()
    assert (out_dir / "fig_quality.png").exists()
    assert (out_dir / "fig_pareto.png").exists()
    assert (out_dir / "fig_reward_curves.png").exists()


def test_handles_in_flight_run_with_nan_and_zero_steps(tmp_path):
    """NaN pass@1 + steps=0 rows should be dropped or gracefully labeled,
    not produce unreadable charts or crash."""
    summary = tmp_path / "summary.csv"
    pd.DataFrame(
        [
            {
                "experiment": "experiment_a",
                "run_id": "ok",
                "best_strict_pass_at_1": 0.6012,
                "best_mean_correctness": 0.6647,
                "wall_seconds": 17 * 3600,
                "steps": 500,
            },
            {
                "experiment": "experiment_b",
                "run_id": "in-flight",
                "best_strict_pass_at_1": float("nan"),
                "best_mean_correctness": float("nan"),
                "wall_seconds": 0,
                "steps": 0,
            },
        ]
    ).to_csv(summary, index=False)
    out_dir = tmp_path / "figures"
    generate_figures.main(summary_csv=summary, out_dir=out_dir)
    # All four PNGs must exist — in-flight row is dropped, not crashing.
    for name in ("fig_throughput", "fig_quality", "fig_pareto", "fig_reward_curves"):
        assert (out_dir / f"{name}.png").exists()
