"""Bridge verl's metric_logger to our RunLogger.

verl 0.7.1 doesn't expose native callbacks. We monkey-patch its
Tracking class to fork writes to our JSONL logger.
"""
from __future__ import annotations

import os
from thinking_rl.logging import RunLogger

_GLOBAL_LOGGER: RunLogger | None = None


def init_from_env() -> RunLogger | None:
    """Create a RunLogger if THINKING_RL_RESULT_DIR is set."""
    global _GLOBAL_LOGGER
    run_dir = os.environ.get("THINKING_RL_RESULT_DIR")
    if not run_dir:
        return None
    experiment = os.environ.get("THINKING_RL_EXPERIMENT", "unknown")
    _GLOBAL_LOGGER = RunLogger(run_dir=run_dir, experiment=experiment, config={})
    _GLOBAL_LOGGER.start()
    return _GLOBAL_LOGGER


def log_verl_metrics(step: int, metrics: dict) -> None:
    """Called from patched verl Tracking each training step."""
    if _GLOBAL_LOGGER is None:
        return
    nested = {
        "timing": {
            "rollout_s": metrics.get("timing/gen", 0.0),
            "training_s": metrics.get("timing/actor_update", 0.0),
        },
        "quality": {
            "mean_reward": metrics.get("critic/rewards/mean", 0.0),
            "reward_std": metrics.get("critic/rewards/std", 0.0),
        },
        "training": {
            "policy_loss": metrics.get("actor/policy_loss", 0.0),
            "kl_div": metrics.get("actor/kl_loss", 0.0),
            "grad_norm": metrics.get("actor/grad_norm", 0.0),
        },
    }
    _GLOBAL_LOGGER.log_step(step, nested)


def finalize() -> None:
    if _GLOBAL_LOGGER:
        _GLOBAL_LOGGER.finalize()
