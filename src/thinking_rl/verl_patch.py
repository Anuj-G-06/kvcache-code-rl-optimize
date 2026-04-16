"""Monkey-patch verl's metric logging to also write to our RunLogger."""


def apply_patch():
    try:
        from verl.utils.tracking import Tracking
        from thinking_rl.verl_callback import log_verl_metrics, init_from_env

        init_from_env()

        original_log = Tracking.log

        def patched_log(self, data, step=None):
            original_log(self, data, step=step)
            if step is not None:
                log_verl_metrics(step, data)

        Tracking.log = patched_log
    except ImportError:
        pass  # verl not installed
