# PSC Bridges-2 Deployment (Side Track)

Reproducibility check for cloud experiments. Runs on H100 partition only.

## Prerequisites

- PSC Bridges-2 allocation under project `cis260009p`
- Repo cloned at `/ocean/projects/cis260009p/${USER}/thinking-model-rl`

## One-time setup

### Option A: Singularity container (recommended)

```bash
./psc/build_singularity.sh
```

Builds `verl-rollout.sif` (~10 GB) at `/ocean/projects/cis260009p/${USER}/`.

### Option B: Conda environment (fallback)

```bash
./psc/setup_conda.sh
```

Creates conda env at `/ocean/projects/cis260009p/${USER}/conda_envs/thinking-rl-h100`.

## Running experiments

```bash
sbatch psc/run_h100.sh experiment_a --steps 1000
```

Check status:
```bash
squeue -u $USER
tail -f logs/psc_<JOBID>.log
```

## Known issues

- V100 nodes are incompatible (no FP8 support). Use H100 partition only.
- First run may queue 30 min to 2 hr depending on H100 availability.
- Results land in `results/<experiment>/<timestamp>/` same as cloud runs.
