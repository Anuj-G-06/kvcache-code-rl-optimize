#!/bin/bash
set -euo pipefail

# scripts/run_experiment.sh
# Hardware-agnostic verl GRPO launcher for experiments A-F.
#
# Usage:
#   ./scripts/run_experiment.sh <experiment> [--steps N] [--dry-run]
#   ./scripts/run_experiment.sh --all [--steps N]
#
# Required env vars:
#   PROJECT_ROOT  — path to repo root (absolute)
#   HF_HOME       — HuggingFace model cache directory

STEPS="${STEPS:-1000}"
DRY_RUN=0
RUN_ALL=0
EXPERIMENT=""

# Parse args — accepts experiment name as positional, OR flag-only invocation.
while [ "$#" -gt 0 ]; do
    case "$1" in
        --steps) STEPS="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        --all) RUN_ALL=1; shift ;;
        --*) echo "Unknown flag: $1"; exit 1 ;;
        *) EXPERIMENT="$1"; shift ;;
    esac
done

# Default experiment if none specified and --all not set
if [ -z "$EXPERIMENT" ] && [ "$RUN_ALL" = "0" ]; then
    EXPERIMENT="experiment_a"
fi

# ── Required env vars ────────────────────────────────────────────
: "${PROJECT_ROOT:?PROJECT_ROOT must be set (repo root)}"
: "${HF_HOME:?HF_HOME must be set (model cache)}"

# ── Hardware detection ───────────────────────────────────────────
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "ERROR: nvidia-smi not found. This script requires an NVIDIA GPU."
    exit 1
fi

N_GPUS=$(nvidia-smi --query-gpu=count --format=csv,noheader,nounits | head -1)
CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | awk '{print int($1)}')
TOTAL_VRAM=$(( VRAM_MB * N_GPUS ))

echo "Detected ${N_GPUS} GPU(s), compute cap ${CC:0:1}.${CC:1}, ${VRAM_MB} MB per GPU (${TOTAL_VRAM} MB total)"

if [ "$CC" -lt 89 ]; then
    echo "ERROR: compute cap <8.9 detected. FP8 KV cache requires Ada Lovelace or Hopper."
    echo "       Supported GPUs: RTX 4090, L4, RTX 6000 Ada, L40S, H100, H200."
    exit 1
fi

# ── Parallelism strategy (auto-pick) ─────────────────────────────
# Total VRAM ≥48 GB AND per-GPU VRAM ≥20 GB → data parallel (replicas).
# Otherwise → tensor parallel (pooled KV cache).
if [ "$TOTAL_VRAM" -ge 49152 ] && [ "$VRAM_MB" -ge 20000 ]; then
    TP=1
else
    TP=$N_GPUS
fi
# GPU memory utilization for vLLM — auto-scale based on VRAM
# H100 (80GB): model ~13GB leaves ~67GB → 0.7 is safe
# L40S (48GB): model ~13GB leaves ~35GB → 0.4 needed
# L4   (24GB): model ~13GB leaves ~11GB → 0.4 tight
if [ "$VRAM_MB" -ge 65000 ]; then
    GPU_MEM_UTIL=0.7
    MAX_NUM_SEQS=256
    MAX_BATCHED_TOKENS=8192
elif [ "$VRAM_MB" -ge 40000 ]; then
    GPU_MEM_UTIL=0.5
    MAX_NUM_SEQS=64
    MAX_BATCHED_TOKENS=4096
else
    GPU_MEM_UTIL=0.4
    MAX_NUM_SEQS=32
    MAX_BATCHED_TOKENS=2048
fi
echo "Parallelism: TP=${TP}, total GPUs=${N_GPUS}, vLLM gpu_mem_util=${GPU_MEM_UTIL}"

[ "$DRY_RUN" = "1" ] && { echo "Dry run complete — exiting before launch."; exit 0; }

# ── Environment setup ────────────────────────────────────────────
cd "${PROJECT_ROOT}"
unset ROCR_VISIBLE_DEVICES 2>/dev/null || true
# VLLM_USE_V1 is set per-experiment inside run_one() — FP8 KV cache
# (experiments C/D/F) is only supported on vLLM V0.
# Raise Ray's OOM kill threshold (default 0.95 is too aggressive for verl's
# multi-process architecture which legitimately uses 90%+ of system RAM)
export RAY_memory_usage_threshold=0.99

# Torch 2.9 (sglang venv) needs libcudart.so.12 >= 12.5. The AMI's system
# nvcc is 12.0 and lacks `cudaGetDriverEntryPointByVersion`. Prepend the
# torch-bundled runtime so Ray/sglang subprocesses pick up the right one.
if [ -n "${VIRTUAL_ENV:-}" ]; then
    _TORCH_LIB="${VIRTUAL_ENV}/lib/python3.12/site-packages/torch/lib"
    _NVIDIA_CUDART_LIB="${VIRTUAL_ENV}/lib/python3.12/site-packages/nvidia/cuda_runtime/lib"
    if [ -d "${_TORCH_LIB}" ]; then
        export LD_LIBRARY_PATH="${_TORCH_LIB}:${_NVIDIA_CUDART_LIB}:${LD_LIBRARY_PATH:-}"
    fi
fi

# ── Data prep ────────────────────────────────────────────────────
if [ ! -f data/mbpp_train.parquet ]; then
    echo "Preprocessing MBPP train split..."
    python scripts/preprocess_data.py --output data/ --split train
fi
if [ ! -f data/mbpp_test.parquet ]; then
    echo "Preprocessing MBPP test split (held-out eval)..."
    python scripts/preprocess_data.py --output data/ --split test
fi

# ── Base config (shared across all experiments) ──────────────────
BASE_ARGS=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    algorithm.kl_ctrl.kl_coef=0.04
    algorithm.kl_penalty=kl

    data.train_files=./data/mbpp_train.parquet
    data.val_files=./data/mbpp_test.parquet
    data.max_prompt_length=1024
    data.max_response_length=512
    data.train_batch_size=8

    reward.num_workers=2

    custom_reward_function.path=reward/thinking_reward.py
    custom_reward_function.name=thinking_reward_function

    actor_rollout_ref.hybrid_engine=True
    actor_rollout_ref.model.path=Qwen/Qwen2.5-Coder-3B-Instruct
    actor_rollout_ref.model.lora_rank=16
    actor_rollout_ref.model.lora_alpha=32
    'actor_rollout_ref.model.target_modules=[q_proj,v_proj,k_proj,o_proj]'
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa

    actor_rollout_ref.actor.strategy=fsdp
    actor_rollout_ref.actor.optim.lr=5e-6
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1
    actor_rollout_ref.actor.ppo_mini_batch_size=8
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=0.04
    actor_rollout_ref.actor.clip_ratio=0.2
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False

    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.n=4
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${TP}
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS}
    actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_BATCHED_TOKENS}
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4

    # Validation sampling override — verl's default val_kwargs.temperature=0
    # triggers a Qwen2.5-Coder-3B greedy-loop bug under SGLang where the
    # argmax after the assistant-header is '\n', looping until max_new_tokens.
    # Match Qwen's generation_config.json defaults so val actually generates
    # code rather than 512 newlines.
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7
    actor_rollout_ref.rollout.val_kwargs.top_p=0.8
    actor_rollout_ref.rollout.val_kwargs.top_k=20
    actor_rollout_ref.rollout.val_kwargs.do_sample=True

    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4
    actor_rollout_ref.ref.fsdp_config.param_offload=True

    trainer.n_gpus_per_node=${N_GPUS}
    trainer.nnodes=1
    trainer.total_training_steps=${STEPS}
    trainer.project_name=thinking-model-rl-code
    'trainer.logger=["console","wandb"]'
    trainer.save_freq=25
    trainer.test_freq=25
    trainer.max_actor_ckpt_to_keep=5
    trainer.val_before_train=True
    trainer.resume_mode=auto
    trainer.critic_warmup=0
)

run_one() {
    local exp="$1"
    echo "═════════════════════════════════════════════════════════"
    echo "Running ${exp} for ${STEPS} steps"
    echo "Started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "═════════════════════════════════════════════════════════"

    # Default to V1 for A/B; C/D flip to V0 inside their own case below.
    # vLLM 0.10 V1 rejects --kv-cache-dtype; V0 accepts fp8.
    export VLLM_USE_V1=1

    local run_id
    run_id="$(date -u +%Y%m%dT%H%M%SZ)"
    local result_dir="results/${exp}/${run_id}"
    mkdir -p "${result_dir}"
    export THINKING_RL_RESULT_DIR="${result_dir}"
    export THINKING_RL_EXPERIMENT="${exp}"
    export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"
    export PYTHONSTARTUP="${PROJECT_ROOT}/src/thinking_rl/_preload.py"

    local start_utc
    start_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local git_sha
    git_sha="$(git -C "${PROJECT_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
    local git_dirty=false
    if ! git -C "${PROJECT_ROOT}" diff --quiet HEAD 2>/dev/null; then
        git_dirty=true
    fi
    local gpu_model
    gpu_model="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -d ',' | xargs || echo unknown)"
    local hostname_str
    hostname_str="$(hostname 2>/dev/null || echo unknown)"

    META_EXPERIMENT="${exp}" \
    META_RUN_ID="${run_id}" \
    META_STEPS="${STEPS}" \
    META_GIT_SHA="${git_sha}" \
    META_GIT_DIRTY="${git_dirty}" \
    META_HOSTNAME="${hostname_str}" \
    META_GPU_MODEL="${gpu_model}" \
    META_VRAM_MB="${VRAM_MB}" \
    META_N_GPUS="${N_GPUS}" \
    META_START_UTC="${start_utc}" \
    META_PATH="${result_dir}/metadata.json" \
    python3 - <<'PY'
import json, os
doc = {
    "experiment": os.environ["META_EXPERIMENT"],
    "run_id": os.environ["META_RUN_ID"],
    "steps": int(os.environ["META_STEPS"]),
    "git_sha": os.environ["META_GIT_SHA"],
    "git_dirty": os.environ["META_GIT_DIRTY"] == "true",
    "hostname": os.environ["META_HOSTNAME"],
    "gpu_model": os.environ["META_GPU_MODEL"],
    "vram_mb_per_gpu": int(os.environ["META_VRAM_MB"]),
    "n_gpus": int(os.environ["META_N_GPUS"]),
    "start_utc": os.environ["META_START_UTC"],
    "end_utc": None,
    "wall_seconds": None,
}
with open(os.environ["META_PATH"], "w") as f:
    json.dump(doc, f, indent=2)
PY

    local args=()
    case "$exp" in
        experiment_a)
            args=(actor_rollout_ref.rollout.enforce_eager=True
                  actor_rollout_ref.rollout.enable_prefix_caching=False
                  actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}) ;;
        experiment_b)
            args=(actor_rollout_ref.rollout.enable_prefix_caching=True
                  actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}) ;;
        experiment_c)
            # vLLM 0.15 V1 + FP8 KV. Uses the thinking-rl-v18 venv (torch 2.9.1).
            # verl 0.7.1 hardcodes AsyncLLM (V1), so V0 isn't viable on vLLM 0.10.
            args=(actor_rollout_ref.rollout.enable_prefix_caching=False
                  +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=fp8_e4m3
                  actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}) ;;
        experiment_d)
            # vLLM 0.15 V1 + APC + FP8 (thinking-rl-v18 venv).
            args=(actor_rollout_ref.rollout.enable_prefix_caching=True
                  +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_dtype=fp8_e4m3
                  actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEM_UTIL}) ;;
        experiment_e)
            # SGLang multi-turn + LoRA via new engine_workers impl.
            #
            # peft_merge=False: the merged-base path ships the whole 6 GB base
            # model (including fp32 embedding, 1.2 GB alone) to SGLang each
            # sync, which OOMs on 48 GB L40S alongside model+optimizer+SGLang.
            # Set to False so we only ship LoRA deltas (MB-scale) after the
            # initial base is loaded by SGLang via load_format=auto.
            # base_sync_done is init'd True when load_format!="dummy", so the
            # conditional base-resync block in engine_workers doesn't fire.
            #
            # param/optimizer_offload=True required for correct train-mode
            # re-entry (_context_switch reloads to GPU only if _offload_enabled).
            args=(trainer.use_legacy_worker_impl=disable
                  actor_rollout_ref.rollout.name=sglang
                  actor_rollout_ref.rollout.load_format=auto
                  +actor_rollout_ref.model.lora.rank=16
                  +actor_rollout_ref.model.lora.alpha=32
                  '+actor_rollout_ref.model.lora.target_modules=[q_proj,v_proj,k_proj,o_proj]'
                  +actor_rollout_ref.model.lora.merge=False
                  actor_rollout_ref.actor.fsdp_config.param_offload=True
                  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
                  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=128
                  actor_rollout_ref.rollout.enable_prefix_caching=False
                  +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=triton
                  actor_rollout_ref.rollout.gpu_memory_utilization=0.3
                  actor_rollout_ref.rollout.multi_turn.enable=True
                  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5
                  custom_reward_function.path=reward/multi_turn_reward.py
                  custom_reward_function.name=multi_turn_thinking_reward) ;;
        experiment_f)
            # SGLang multi-turn + APC + FP8 KV + LoRA (same engine_workers path as E).
            args=(trainer.use_legacy_worker_impl=disable
                  actor_rollout_ref.rollout.name=sglang
                  actor_rollout_ref.rollout.load_format=auto
                  +actor_rollout_ref.model.lora.rank=16
                  +actor_rollout_ref.model.lora.alpha=32
                  '+actor_rollout_ref.model.lora.target_modules=[q_proj,v_proj,k_proj,o_proj]'
                  +actor_rollout_ref.model.lora.merge=False
                  actor_rollout_ref.actor.fsdp_config.param_offload=True
                  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
                  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=128
                  actor_rollout_ref.rollout.enable_prefix_caching=True
                  +actor_rollout_ref.rollout.engine_kwargs.sglang.kv_cache_dtype=fp8_e4m3
                  +actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=flashinfer
                  actor_rollout_ref.rollout.gpu_memory_utilization=0.3
                  actor_rollout_ref.rollout.multi_turn.enable=True
                  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5
                  custom_reward_function.path=reward/multi_turn_reward.py
                  custom_reward_function.name=multi_turn_thinking_reward) ;;
        *) echo "Unknown experiment: $exp"; exit 1 ;;
    esac

    python -m verl.trainer.main_ppo \
        "${BASE_ARGS[@]}" \
        "${args[@]}" \
        trainer.experiment_name="${exp}" \
        2>&1 | tee "${result_dir}/train.log"

    local end_utc
    end_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    local wall_seconds
    wall_seconds=$(( $(date -u -d "${end_utc}" +%s) - $(date -u -d "${start_utc}" +%s) ))
    META_PATH="${result_dir}/metadata.json" \
    META_END_UTC="${end_utc}" \
    META_WALL_SECONDS="${wall_seconds}" \
    python3 - <<'PY'
import json, os
p = os.environ["META_PATH"]
with open(p) as f:
    d = json.load(f)
d["end_utc"] = os.environ["META_END_UTC"]
d["wall_seconds"] = int(os.environ["META_WALL_SECONDS"])
with open(p, "w") as f:
    json.dump(d, f, indent=2)
PY

    echo "Finished ${exp}: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
}

if [ "$RUN_ALL" = "1" ]; then
    for e in experiment_a experiment_b experiment_c experiment_d experiment_e experiment_f; do
        run_one "$e"
    done
else
    run_one "$EXPERIMENT"
fi
