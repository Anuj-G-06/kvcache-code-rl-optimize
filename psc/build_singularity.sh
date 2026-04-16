#!/bin/bash
set -euo pipefail

# psc/build_singularity.sh
# One-time: build verl Singularity container from official Docker image.
# Run on a PSC login node (has internet access).

PROJECT_DIR="/ocean/projects/cis260009p/${USER}"
SIF_PATH="${PROJECT_DIR}/verl-rollout.sif"

if [ -f "$SIF_PATH" ]; then
    echo "$SIF_PATH already exists. Remove it to rebuild."
    exit 0
fi

module load singularity

echo "Building Singularity container (this takes ~10 minutes)..."
singularity build "$SIF_PATH" \
    docker://verlai/verl:ngc-cu124-vllm0.10.0-mcore0.12.0-te2.2

echo "Built $SIF_PATH ($(du -h "$SIF_PATH" | cut -f1))"
