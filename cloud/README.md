# Cloud Deployment

Primary deployment for experiments A-F. Requires NVIDIA GPU with compute capability >= 8.9 (Ada Lovelace or Hopper).

## Supported GPUs

| GPU | Compute cap | VRAM | All 6 experiments? |
|-----|-------------|------|-------------------|
| RTX 4090 | 8.9 | 24 GB | Yes (tight memory) |
| L4 | 8.9 | 24 GB | Yes (tight memory) |
| RTX 6000 Ada | 8.9 | 48 GB | Yes |
| L40S | 8.9 | 48 GB | Yes |
| H100 | 9.0 | 80 GB | Yes |
| H200 | 9.0 | 141 GB | Yes |

Not supported: V100, T4, A100, A10G (no FP8 tensor cores).

## Quickstart

```bash
git clone https://github.com/Anuj-G-06/thinking-model-rl.git
cd thinking-model-rl
./cloud/setup.sh

export PROJECT_ROOT=$(pwd)
export HF_HOME=/workspace/hf_cache

# Single experiment
./scripts/run_experiment.sh experiment_a --steps 1000

# All 6 experiments
./scripts/run_experiment.sh --all --steps 1000
```

## Multi-GPU

Parallelism is auto-detected by `run_experiment.sh`:
- Total VRAM >= 48 GB and per-GPU >= 20 GB: data parallel (N rollout workers)
- Otherwise: tensor parallel (pooled KV cache)

No manual configuration needed.

## Results

Per-experiment outputs land in `results/<experiment>/<timestamp>/`:
- `steps.jsonl` -- one JSON line per training step (metrics, timing, quality)
- `samples.jsonl` -- prompt+completion examples every 100 steps
- `metadata.json` -- run config, git commit, hardware, library versions
- `train.log` -- verl stdout/stderr

Per-run eval JSONs land alongside `train.log` under `evals/`.

## Cost estimates (6 experiments, 1000 steps each)

| Config | Time | Approx cost |
|--------|------|-------------|
| 1x RTX 4090 | ~36 hr | ~$13 (Vast.ai) |
| 1x L40S | ~36 hr | ~$36 (RunPod) |
| 1x H100 | ~36 hr | ~$90 (Lambda) |
| 2x L40S | ~18 hr | ~$36 |

## Paper artifacts

After running all experiments:

```bash
python scripts/generate_figures.py --runs-dir results --out figures
```

Produces:
- `figures/fig_throughput.png` — seconds/step per experiment
- `figures/fig_quality.png` — strict pass@1 per experiment
- `figures/fig_pareto.png` — throughput × quality scatter
- `figures/fig_reward_curves.png` — per-checkpoint quality lines

## Troubleshooting

- **GPU compute cap error on startup**: your GPU doesn't support FP8. Use Ada Lovelace (8.9) or Hopper (9.0).
- **OOM on 24 GB cards**: lower `data.train_batch_size` to 8 via `./scripts/run_experiment.sh experiment_a --steps 100` and edit BASE_ARGS in `run_experiment.sh`.
- **verl import errors**: ensure `cloud/setup.sh` completed without errors. Check `pip list | grep verl`.
