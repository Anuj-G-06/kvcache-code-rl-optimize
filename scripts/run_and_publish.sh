#!/bin/bash
set -euo pipefail

# scripts/run_and_publish.sh
# One-shot experiment wrapper: train -> eval all checkpoints -> archive.
# Results land in results/<experiment>/<run_id>/; an optional S3 backup is
# written if THINKING_RL_S3_BACKUP=s3://bucket/prefix is exported.
#
# Usage:
#   ./scripts/run_and_publish.sh <experiment> [--steps N] [--keep-checkpoints]

if [ $# -lt 1 ]; then
    echo "Usage: $0 <experiment> [--steps N] [--keep-checkpoints]"
    exit 1
fi

EXPERIMENT="$1"
shift
STEPS=200
KEEP_CHECKPOINTS=0
while [ $# -gt 0 ]; do
    case "$1" in
        --steps) STEPS="$2"; shift 2 ;;
        --keep-checkpoints) KEEP_CHECKPOINTS=1; shift ;;
        *) echo "Unknown flag: $1"; exit 1 ;;
    esac
done

: "${PROJECT_ROOT:?PROJECT_ROOT must be set}"
: "${HF_HOME:?HF_HOME must be set}"

# Per-experiment venv routing.
# A/B: vLLM 0.10 V1 (thinking-rl venv). FP8 KV unsupported on V1 here.
# C/D: vLLM 0.15 V1 + FP8 KV (thinking-rl-v18 venv, torch 2.9.1 + prebuilt flash-attn).
# E/F: SGLang (thinking-rl-sglang venv).
case "${EXPERIMENT}" in
    experiment_c|experiment_d)
        VENV="${HOME}/.venv/thinking-rl-v18" ;;
    experiment_e|experiment_f)
        VENV="${HOME}/.venv/thinking-rl-sglang" ;;
    *)
        VENV="${HOME}/.venv/thinking-rl" ;;
esac
if [ -f "${VENV}/bin/activate" ]; then
    echo "Activating venv: ${VENV}"
    # shellcheck disable=SC1091
    source "${VENV}/bin/activate"
fi

# torch 2.9 (sglang venv) needs libcudart.so.12 >= 12.5 (cudaGetDriverEntryPointByVersion).
# System nvcc on the AMI is 12.0 which lacks the symbol. Prepend the torch-bundled
# CUDA runtime so subprocesses (sglang http server, ray workers) pick it up first.
TORCH_LIB="${VENV}/lib/python3.12/site-packages/torch/lib"
NVIDIA_CUDART_LIB="${VENV}/lib/python3.12/site-packages/nvidia/cuda_runtime/lib"
export LD_LIBRARY_PATH="${TORCH_LIB}:${NVIDIA_CUDART_LIB}:${LD_LIBRARY_PATH:-}"

cd "${PROJECT_ROOT}"

# Train. run_experiment.sh creates results/<exp>/<run_id>/ with train.log +
# metadata.json. Pick the newest dir by mtime afterwards — timestamps in the
# run_id make mtime order == creation order.
./scripts/run_experiment.sh "${EXPERIMENT}" --steps "${STEPS}"

RUN_ID="$(ls -1t "results/${EXPERIMENT}/" 2>/dev/null | head -1)"
if [ -z "${RUN_ID}" ] || [ ! -d "results/${EXPERIMENT}/${RUN_ID}" ]; then
    echo "ERROR: could not find a run directory under results/${EXPERIMENT}/" >&2
    exit 1
fi
RESULT_DIR="results/${EXPERIMENT}/${RUN_ID}"
echo "=== Run complete: run_id=${RUN_ID}  result_dir=${RESULT_DIR} ==="

# Eval every global_step_N checkpoint directly from its training location.
# Copying the whole checkpoint dir (13 GB/each for a 3B model with FSDP-sharded
# resume files) filled /data on L40S. eval_correctness.py only needs the
# actor/lora_adapter subdir (~30 MB).
CKPT_SRC="checkpoints/thinking-model-rl-code/${EXPERIMENT}"
CKPTS=()
for d in "${CKPT_SRC}"/global_step_*; do
    [ -d "$d/actor/lora_adapter" ] && CKPTS+=("$d")
done
if [ "${#CKPTS[@]}" -gt 0 ]; then
    echo "=== Evaluating ${#CKPTS[@]} checkpoints ==="
    # Do NOT let eval failure block archiving.
    if ! python scripts/eval_correctness.py \
            --checkpoints "${CKPTS[@]}" \
            --val-parquet data/mbpp_test.parquet \
            --out-dir "${RESULT_DIR}/evals"; then
        echo "WARNING: eval_correctness.py exited non-zero; continuing with partial evals"
    fi
else
    echo "WARNING: no LoRA checkpoints found under ${RESULT_DIR}/checkpoints/"
fi

# Optional S3 backup — set THINKING_RL_S3_BACKUP=s3://bucket/prefix to enable.
# Missing aws CLI is non-fatal.
if [ -n "${THINKING_RL_S3_BACKUP:-}" ]; then
    if command -v aws >/dev/null 2>&1; then
        S3_RUN_URI="${THINKING_RL_S3_BACKUP%/}/runs/${EXPERIMENT}_${RUN_ID}"
        echo "=== Backing up to ${S3_RUN_URI} ==="
        aws s3 sync "${RESULT_DIR}/" "${S3_RUN_URI}/" || \
            echo "WARNING: S3 backup failed; local results untouched"
    else
        echo "NOTE: THINKING_RL_S3_BACKUP set but aws CLI not found; skipping backup"
    fi
fi

# Archive only the lora_adapter subdirs (small) into the run dir so the run
# is self-describing even after raw checkpoints are purged. Skip the 13 GB
# resume files. Disk on L40S is too tight to carry around full checkpoints.
if [ "${#CKPTS[@]}" -gt 0 ]; then
    mkdir -p "${RESULT_DIR}/adapters"
    for d in "${CKPTS[@]}"; do
        step_name="$(basename "$d")"
        cp -r "$d/actor/lora_adapter" "${RESULT_DIR}/adapters/${step_name}"
    done
    echo "Archived ${#CKPTS[@]} LoRA adapters to ${RESULT_DIR}/adapters/"
fi

# Cleanup local checkpoints (disk is tight on L40S). Keep only if flag set.
if [ "${KEEP_CHECKPOINTS}" = "0" ]; then
    echo "Cleaning up local checkpoints..."
    rm -rf "${CKPT_SRC}"
fi

echo ""
echo "=== Done. Results: ${RESULT_DIR} ==="
