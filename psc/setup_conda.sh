#!/bin/bash
set -euo pipefail

# psc/setup_conda.sh
# Fallback if Singularity build fails. Creates conda env in $PROJECT.

module load anaconda3/2024.10-1
module load cuda/12.6.1

PROJECT_DIR="/ocean/projects/cis260009p/${USER}"
ENV_PATH="${PROJECT_DIR}/conda_envs/thinking-rl-h100"

export PIP_CACHE_DIR="${PROJECT_DIR}/.pip_cache"
export CONDA_PKGS_DIRS="${PROJECT_DIR}/.conda_pkgs"

if [ -d "$ENV_PATH" ]; then
    echo "Conda env already exists at $ENV_PATH"
    echo "To rebuild: conda env remove -p $ENV_PATH"
    exit 0
fi

echo "Creating conda environment at $ENV_PATH..."
conda create -p "$ENV_PATH" python=3.10 -y
conda activate "$ENV_PATH"

# Use cloud lockfile if available for version consistency
if [ -f cloud/requirements.lock.txt ] && [ -s cloud/requirements.lock.txt ]; then
    pip install -r cloud/requirements.lock.txt
else
    echo "No lockfile — installing pinned versions..."
    pip install \
        "torch==2.6.0" \
        "vllm==0.10.0" --only-binary=vllm \
        "verl==0.7.1" \
        "transformers>=4.50,<4.58" \
        "numpy<2.0" \
        "ray[default]>=2.40" \
        "peft>=0.12" \
        "accelerate>=0.34" \
        "datasets>=3.0" \
        "pandas" \
        "pyarrow"
fi

echo "Conda env ready at $ENV_PATH"
echo "Activate with: conda activate $ENV_PATH"
