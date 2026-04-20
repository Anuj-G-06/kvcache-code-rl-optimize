# Diagnostics

One-off scripts used to debug specific issues during development. Kept for reference so future debugging has a head start. Not part of the run pipeline — none of these are referenced from README.md, TEAMMATE.md, or run_and_publish.sh.

- `debug_reward.py` — run the full reward pipeline (format + correctness + length) on a live model, printing scores per sample. Used to verify the reward function isn't accidentally rewarding wrong code.
- `inspect_completions.py` — load base model + optional LoRA and greedy-decode a handful of MBPP prompts to see raw model output. Used to catch prompt-template bugs (model outputting unrelated text).
- `analyze_reward_samples.py` — aggregate the `/tmp/reward_samples.jsonl` file that the patched reward function can emit. Used to inspect reward distribution during a training run.
