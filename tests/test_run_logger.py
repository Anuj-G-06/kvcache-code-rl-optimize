"""Tests for thinking_rl.logging.RunLogger."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from thinking_rl.logging import RunLogger


def test_logger_writes_metadata():
    with tempfile.TemporaryDirectory() as tmp:
        logger = RunLogger(run_dir=tmp, experiment="experiment_a", config={"foo": 1})
        logger.start()
        logger.finalize()
        meta = json.loads((Path(tmp) / "metadata.json").read_text())
        assert meta["experiment"] == "experiment_a"
        assert meta["config_snapshot"] == {"foo": 1}
        assert "start_time" in meta
        assert "end_time" in meta
        # Metadata should capture git commit (even if "unknown" is fine) and versions dict
        assert "git_commit" in meta
        assert "versions" in meta


def test_logger_writes_per_step_jsonl():
    with tempfile.TemporaryDirectory() as tmp:
        logger = RunLogger(run_dir=tmp, experiment="experiment_a", config={})
        logger.start()
        logger.log_step(step=0, metrics={"timing": {"rollout_s": 1.2}, "quality": {"mean_reward": 0.1}})
        logger.log_step(step=1, metrics={"timing": {"rollout_s": 1.3}, "quality": {"mean_reward": 0.15}})
        logger.finalize()
        lines = (Path(tmp) / "steps.jsonl").read_text().strip().split("\n")
        assert len(lines) == 2
        row0 = json.loads(lines[0])
        row1 = json.loads(lines[1])
        assert row0["step"] == 0
        assert row1["step"] == 1
        assert row1["quality"]["mean_reward"] == 0.15
        # Each row should include a timestamp
        assert "timestamp" in row0


def test_logger_writes_samples():
    with tempfile.TemporaryDirectory() as tmp:
        logger = RunLogger(run_dir=tmp, experiment="experiment_a", config={})
        logger.start()
        logger.log_samples(
            step=100,
            samples=[
                {"prompt": "P1", "completion": "C1"},
                {"prompt": "P2", "completion": "C2"},
                {"prompt": "P3", "completion": "C3"},
            ],
        )
        logger.finalize()
        lines = (Path(tmp) / "samples.jsonl").read_text().strip().split("\n")
        assert len(lines) == 3
        for i, line in enumerate(lines):
            row = json.loads(line)
            assert row["step"] == 100
            assert row["prompt"] == f"P{i+1}"


def test_logger_respects_sample_cap():
    """n_samples_per_snapshot caps the number of samples written per call."""
    with tempfile.TemporaryDirectory() as tmp:
        logger = RunLogger(
            run_dir=tmp, experiment="experiment_a", config={}, n_samples_per_snapshot=2
        )
        logger.start()
        samples = [{"prompt": f"P{i}", "completion": "C"} for i in range(5)]
        logger.log_samples(step=0, samples=samples)
        logger.finalize()
        lines = (Path(tmp) / "samples.jsonl").read_text().strip().split("\n")
        assert len(lines) == 2  # capped


def test_logger_finalize_closes_files_idempotent():
    """Calling finalize twice should not raise."""
    with tempfile.TemporaryDirectory() as tmp:
        logger = RunLogger(run_dir=tmp, experiment="experiment_a", config={})
        logger.start()
        logger.finalize()
        logger.finalize()  # second call should be a no-op, not raise


def test_length_stats():
    from thinking_rl.logging import length_stats
    counts = list(range(1, 101))  # 1 to 100
    stats = length_stats(counts)
    assert stats["p50"] == 51
    assert stats["p90"] == 91
    assert stats["max"] == 100
    assert stats["mean"] == 50.5


def test_length_stats_empty():
    from thinking_rl.logging import length_stats
    assert length_stats([]) == {}
