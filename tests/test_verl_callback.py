"""Tests for verl_callback module (unit tests only, no verl runtime)."""
from __future__ import annotations

import os
import json
import tempfile
from pathlib import Path


def test_init_from_env_creates_logger():
    """When THINKING_RL_RESULT_DIR is set, init_from_env returns a RunLogger."""
    from thinking_rl.verl_callback import init_from_env, _GLOBAL_LOGGER
    import thinking_rl.verl_callback as vc

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["THINKING_RL_RESULT_DIR"] = tmp
        os.environ["THINKING_RL_EXPERIMENT"] = "test_exp"
        try:
            logger = init_from_env()
            assert logger is not None
            assert vc._GLOBAL_LOGGER is logger
        finally:
            os.environ.pop("THINKING_RL_RESULT_DIR", None)
            os.environ.pop("THINKING_RL_EXPERIMENT", None)
            if logger:
                logger.finalize()
            vc._GLOBAL_LOGGER = None


def test_init_from_env_returns_none_without_env():
    """Without THINKING_RL_RESULT_DIR, init_from_env returns None."""
    from thinking_rl.verl_callback import init_from_env
    import thinking_rl.verl_callback as vc

    os.environ.pop("THINKING_RL_RESULT_DIR", None)
    vc._GLOBAL_LOGGER = None
    result = init_from_env()
    assert result is None


def test_log_verl_metrics_writes_step():
    """log_verl_metrics writes to the JSONL file via the global logger."""
    from thinking_rl.verl_callback import init_from_env, log_verl_metrics, finalize
    import thinking_rl.verl_callback as vc

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["THINKING_RL_RESULT_DIR"] = tmp
        os.environ["THINKING_RL_EXPERIMENT"] = "test_exp"
        try:
            init_from_env()
            log_verl_metrics(0, {"timing/gen": 1.5, "critic/rewards/mean": 0.3})
            log_verl_metrics(1, {"timing/gen": 1.2, "actor/policy_loss": -0.01})
            finalize()

            lines = (Path(tmp) / "steps.jsonl").read_text().strip().split("\n")
            assert len(lines) == 2
            row0 = json.loads(lines[0])
            assert row0["step"] == 0
            assert row0["timing"]["rollout_s"] == 1.5
            assert row0["quality"]["mean_reward"] == 0.3
        finally:
            os.environ.pop("THINKING_RL_RESULT_DIR", None)
            os.environ.pop("THINKING_RL_EXPERIMENT", None)
            vc._GLOBAL_LOGGER = None
