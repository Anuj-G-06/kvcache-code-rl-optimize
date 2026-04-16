"""Per-step structured logging for experiment runs.

Writes metadata.json once per run (captured at finalize), steps.jsonl
one line per training step, samples.jsonl with prompt+completion
examples optionally sampled every N steps by the caller.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class RunLogger:
    """Writes metadata, per-step metrics, and samples for one experiment run.

    Caller is responsible for invoking start() before any logging, calling
    log_step/log_samples as training proceeds, and calling finalize() at the
    end. finalize() is idempotent.
    """

    def __init__(
        self,
        run_dir: str | os.PathLike,
        experiment: str,
        config: dict,
        sample_every: int = 100,
        n_samples_per_snapshot: int = 10,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.experiment = experiment
        self.config = config
        self.sample_every = sample_every
        self.n_samples = n_samples_per_snapshot
        self._steps_fp = None
        self._samples_fp = None
        self._start_iso: str | None = None
        self._finalized = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._steps_fp is not None:
            raise RuntimeError("RunLogger.start() called twice without finalize()")
        self._start_iso = datetime.now(timezone.utc).isoformat()
        self._steps_fp = open(self.run_dir / "steps.jsonl", "w", buffering=1, encoding="utf-8")
        self._samples_fp = open(self.run_dir / "samples.jsonl", "w", buffering=1, encoding="utf-8")

    def finalize(self) -> None:
        if self._finalized:
            return
        end_iso = datetime.now(timezone.utc).isoformat()
        if self._steps_fp:
            self._steps_fp.close()
            self._steps_fp = None
        if self._samples_fp:
            self._samples_fp.close()
            self._samples_fp = None
        meta = {
            "experiment": self.experiment,
            "run_id": self.run_dir.name,
            "config_snapshot": self.config,
            "git_commit": _git_commit(),
            "hardware": _hardware_info(),
            "versions": _library_versions(),
            "start_time": self._start_iso,
            "end_time": end_iso,
        }
        (self.run_dir / "metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        self._finalized = True

    # ------------------------------------------------------------------
    # Writers
    # ------------------------------------------------------------------

    def log_step(self, step: int, metrics: dict[str, Any]) -> None:
        """Append one JSON line to steps.jsonl with step number and metrics."""
        if self._steps_fp is None:
            raise RuntimeError("RunLogger.log_step called before start() or after finalize()")
        row = {
            "step": step,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **metrics,
        }
        self._steps_fp.write(json.dumps(row) + "\n")

    def log_samples(self, step: int, samples: list[dict]) -> None:
        """Append up to n_samples sample rows to samples.jsonl.

        Recommended schema per sample (for paper analysis):
        {
            "prompt": str,
            "completions": [
                {"text": str, "score_total": float, "score_format": float,
                 "score_correctness": float, "score_length_penalty": float,
                 "response_tokens": int, "turns": int},
                ...  # N=4 completions
            ],
            "ground_truth": str,
            "any_correct": bool  # pass@4
        }
        """
        if self._samples_fp is None:
            raise RuntimeError("RunLogger.log_samples called before start() or after finalize()")
        for s in samples[: self.n_samples]:
            row = {"step": step, **s}
            self._samples_fp.write(json.dumps(row) + "\n")


def length_stats(token_counts: list[int]) -> dict:
    """Compute percentile statistics for a list of token counts.

    Returns dict with keys: p50, p90, p99, max, mean. Empty input → empty dict.
    """
    if not token_counts:
        return {}
    sorted_counts = sorted(token_counts)
    n = len(sorted_counts)
    return {
        "p50": sorted_counts[n // 2],
        "p90": sorted_counts[int(n * 0.9)],
        "p99": sorted_counts[int(n * 0.99)],
        "max": sorted_counts[-1],
        "mean": round(sum(sorted_counts) / n, 1),
    }


# ----------------------------------------------------------------------
# Environment capture helpers
# ----------------------------------------------------------------------

def _git_commit() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:
        return "unknown"


def _hardware_info() -> dict:
    info: dict[str, Any] = {"provider": os.environ.get("CLOUD_PROVIDER", "unknown")}
    try:
        info["gpu"] = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
            .split("\n")[0]
        )
        info["gpu_count"] = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=count", "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
            .split("\n")[0]
        )
        info["driver"] = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
            .split("\n")[0]
        )
    except Exception:
        pass
    return info


def _library_versions() -> dict:
    versions = {}
    for lib in ["torch", "vllm", "verl", "transformers", "peft", "ray"]:
        try:
            mod = __import__(lib)
            versions[lib] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[lib] = "not installed"
    return versions
