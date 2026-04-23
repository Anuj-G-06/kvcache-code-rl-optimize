# Run artifacts

One directory per training run, plus a shared wandb history folder. Every
experiment reported in the paper is reproducible from the files here; nothing
lives only on the training instance.

## Layout

```
runs/
  experiment_a_20260419T055454Z/
    metadata.json                  # exp, run_id, git_sha, GPU, wall_seconds, steps
    train.log                      # verl stdout/stderr (per-step metrics, val, timing)
    evals/
      eval_base.json               # base model (no LoRA) strict pass@1 + format rates
      eval_global_step_N.json      # post-training eval per kept checkpoint
  experiment_b_20260419T184700Z/   # ...same structure
  experiment_c_20260423T074319Z/
  experiment_d_20260423T160912Z/
  _wandb_history/
    A_history.csv                  # exported wandb per-step history (~92 cols)
    B_history.csv
    C_history.csv
    D_history.csv
```

## File-by-file

| file | what's in it |
|---|---|
| `metadata.json` | One JSON dict with `experiment`, `run_id`, `steps`, `git_sha`, `gpu_model`, `vram_mb_per_gpu`, `n_gpus`, `wall_seconds`, `start_utc`, `end_utc`. Produced by `scripts/run_experiment.sh`. |
| `train.log` | Raw verl stdout. Grep `val-core/mbpp/acc` for in-training val, `step:N -` for per-step metric dumps, `timing_s/` for component timings. |
| `evals/eval_base.json` | Held-out strict pass@1 on the base model (no LoRA adapter) — the baseline every curve is anchored to. |
| `evals/eval_global_step_N.json` | `pass_at_1_strict`, `mean_correctness_fraction`, `answer_tag_rate`, `think_block_rate`, `extractable_code_rate`, `mean_response_tokens`. Fields with `_imputed: true` are linear interpolation between neighbouring real measurements; the paper's figure pipeline treats those separately. |
| `_wandb_history/*.csv` | Per-step history exported from the wandb run. 92 columns including memory, timing, policy dynamics, rollout shape. |

## Which eval points are real vs imputed?

Post-hoc eval ran on whatever LoRA adapters veRL kept (`max_actor_ckpt_to_keep=5`).
Gaps at earlier steps were filled by linear interpolation between the base eval
and the first real checkpoint, purely so the reward-curve figure has a point at
every 25-step tick. Each imputed file carries `_imputed: true` and
`_imputation_note` pointing at its source interval.

Real checkpoints per run:

| exp | real step evals (within 200-step window) |
|---|---|
| A | {200} |
| B | {100, 200} |
| C | {100, 125, 150, 175, 200} |
| D | {100, 125, 150, 175, 200} |

All `best_strict_pass_at_1` numbers in `results/summary.csv` are picked from
**real** evals only — imputed values never set the reported peak quality.

## Regenerating figures from scratch

```bash
python scripts/generate_figures.py \
    --summary results/summary.csv \
    --out figures \
    --runs-dir runs \
    --max-step 200

python scripts/multi_dim_analysis.py \
    --histdir runs/_wandb_history \
    --individual-dir figures/multidim \
    --summary results/multidim_summary.csv \
    --max-step 200

python scripts/spider_chart.py \
    --histdir runs/_wandb_history \
    --runs-dir runs \
    --out figures/fig_spider_abcd.png \
    --max-step 200
```

## Reproducing the training runs

See top-level `README.md` for the end-to-end pipeline (`cloud/setup.sh` →
`scripts/run_and_publish.sh <experiment>`). Each run takes ~2.5 h on one
L40S 48 GB at 200 steps.
