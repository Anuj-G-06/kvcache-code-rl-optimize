#!/bin/bash
set -euo pipefail

# cloud/setup.sh
# One-time setup on a fresh cloud VM with NVIDIA GPU.
# Creates a Python venv, installs deps, downloads model, preprocesses data.

echo "=== Cloud Setup ==="

# ── Validate hardware ────────────────────────────────────────────
if ! command -v nvidia-smi >/dev/null; then
    echo "ERROR: nvidia-smi not found. Is this a GPU VM?"
    exit 1
fi
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
if [ "$CC" -lt 89 ]; then
    echo "ERROR: GPU compute capability ${CC:0:1}.${CC:1} < 8.9. Need Ada Lovelace or Hopper."
    exit 1
fi
echo "GPU check passed (cc ${CC:0:1}.${CC:1})."

# ── Create virtual environment ───────────────────────────────────
VENV_DIR="${HOME}/.venv/thinking-rl"
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment at ${VENV_DIR}..."
    python3 -m venv "$VENV_DIR" --system-site-packages
fi
source "${VENV_DIR}/bin/activate"
echo "Using Python: $(which python) ($(python --version))"

# ── Python deps ──────────────────────────────────────────────────
pip install --upgrade pip
if [ -s cloud/requirements.lock.txt ]; then
    echo "Installing from lockfile..."
    pip install -r cloud/requirements.lock.txt
else
    echo "No lockfile found — installing pinned compatible versions..."
    pip install \
        "torch==2.7.1" \
        "vllm==0.10.0" \
        "verl==0.7.1" \
        "transformers>=4.50,<4.58" \
        "peft>=0.12" \
        "accelerate>=0.34" \
        "datasets>=3.0" \
        "pandas" \
        "pyarrow" \
        "wandb" \
        "ray[default]>=2.40" \
        "numpy<2.0"
fi

# ── FlashAttention-2 (required by verl's padding utilities) ──────
if ! python -c "import flash_attn" 2>/dev/null; then
    echo "Installing FlashAttention-2 (requires CUDA toolkit)..."
    if ! command -v nvcc >/dev/null; then
        sudo apt update && sudo apt install -y nvidia-cuda-toolkit
    fi
    pip install flash-attn --no-build-isolation
fi

# ── HF model cache ───────────────────────────────────────────────
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
mkdir -p "$HF_HOME"
echo "HF_HOME=${HF_HOME}"

# ── Pre-download model weights ───────────────────────────────────
echo "Downloading Qwen2.5-Coder-3B-Instruct..."
python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM
m = 'Qwen/Qwen2.5-Coder-3B-Instruct'
AutoTokenizer.from_pretrained(m)
AutoModelForCausalLM.from_pretrained(m)
print('Model downloaded successfully.')
"

# ── Preprocess training data ─────────────────────────────────────
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
echo "Preprocessing MBPP dataset..."
python scripts/preprocess_data.py --output data/ --split train
python scripts/preprocess_data.py --output data/ --split test

echo ""
echo "=== Cloud setup complete. ==="
echo ""
echo "Before running experiments, activate the venv:"
echo "  source ${VENV_DIR}/bin/activate"
echo ""
echo "Then run:"
echo "  export PROJECT_ROOT=\$(pwd)"
echo "  export HF_HOME=${HF_HOME}"
echo "  ./scripts/run_experiment.sh experiment_a --steps 1000"
