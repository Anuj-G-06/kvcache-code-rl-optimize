#!/bin/bash
#SBATCH -N 1
#SBATCH -p GPU-shared
#SBATCH --gpus=h100-80:1
#SBATCH -t 8:00:00
#SBATCH --output=logs/psc_%j.log
#SBATCH --error=logs/psc_%j.err
#SBATCH -J kv-rollout

# psc/run_h100.sh
# Usage: sbatch psc/run_h100.sh experiment_a [--steps 1000]

set -euo pipefail

EXPERIMENT="${1:-experiment_a}"
shift 2>/dev/null || true
EXTRA_ARGS="$*"

module load singularity

PROJECT_DIR="/ocean/projects/cis260009p/${USER}/thinking-model-rl"
SIF_PATH="/ocean/projects/cis260009p/${USER}/verl-rollout.sif"
HF_HOME="/ocean/projects/cis260009p/${USER}/hf_cache"

cd "${PROJECT_DIR}"
mkdir -p logs "${HF_HOME}"

singularity exec --nv \
    --bind "${PROJECT_DIR}:${PROJECT_DIR}" \
    --bind "${HF_HOME}:${HF_HOME}" \
    --env "PROJECT_ROOT=${PROJECT_DIR}" \
    --env "HF_HOME=${HF_HOME}" \
    "${SIF_PATH}" \
    bash scripts/run_experiment.sh "${EXPERIMENT}" ${EXTRA_ARGS}
