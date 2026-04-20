# thinking-model-rl

Reinforcement Learning on local LLMs to improve **thought trajectory quality** for code generation, with **KV cache-aware multi-turn rollout optimisation**.

Uses **GRPO** (Group Relative Policy Optimization) — the algorithm behind DeepSeek-R1 — to reward the model for producing well-structured, correct chain-of-thought reasoning before writing Python code. The KV cache subsystem manages cache lifecycle during GRPO rollouts to accelerate generation throughput without degrading reward signal quality.

## How it works

### GRPO Training Loop

For each training prompt (from MBPP — 374 basic Python problems), the model generates `N` completions (default: 4). Each completion uses `<think>…</think><answer>…</answer>` format. Completions are scored by two reward signals:

| Signal | Weight | What it measures |
|--------|--------|------------------|
| **Format** | 0.1 | Valid `<think>` and `<answer>` tags present |
| **Correctness** | 0.9 | Extracted code passes unit tests (subprocess execution) |
| **Length penalty** | — | Soft penalty for thinking chains exceeding 300 words |

Anti-reward-hacking defences prevent gaming: KL penalty against the frozen reference policy, reward clipping to [-5, 5], minimum thinking word count, and bigram repetition detection.

GRPO computes group-relative advantages and updates the LoRA adapters via a clipped objective — no value head, no separate critic model.

### KV Cache Optimisation

The generation (rollout) phase dominates 75-86% of total RL training time. This project implements four complementary KV cache management strategies at the **orchestration layer** — controlling *when* to retain, evict, quantize, and offload cache:

| Strategy | What it does | When it helps |
|----------|-------------|---------------|
| **Prefix Sharing** | Compute prompt KV once, share across N GRPO completions | Every batch — saves (N-1) × prefill cost per prompt |
| **FP8 Quantization** | Halve KV cache memory via E4M3 format | Enables larger batches or longer contexts at same GPU budget |
| **TTL Pinning** | Pin KV cache during tool calls (code execution) instead of evicting | Multi-turn agent loops — skip re-prefill after sandbox returns |
| **Tiered Offload** | Selective GPU→CPU migration; keep shared prefixes hot | Rollout↔training phase transitions |

These strategies are tested independently and combined across six experimental configurations (A through F). Experiments A–C progressively optimize single-turn rollouts on vLLM. Experiment D combines APC + FP8. Experiment E changes the rollout paradigm with SGLang multi-turn. Experiment F is the full stack: SGLang multi-turn + APC + FP8.

### Multi-Turn Agent Loop

In experiment E, the system runs an iterative generate→execute→fix loop using SGLang:

```
Turn 1: LLM generates code
  └─ Sandbox executes code against test cases
  └─ KV cache RETAINED across turns (not evicted)
Turn 2: LLM reads execution result, generates fix (resumes from warm cache)
  └─ Sandbox re-executes
...
Until: All tests pass OR max turns (default: 5) reached
```

SGLang retains the KV cache across turns, so turns 2+ only prefill the new sandbox output rather than re-encoding the entire conversation history.

## Experimental Configurations

| Config | File | Strategies Enabled | Key Setting |
|--------|------|-------------------|-------------|
| **A** | `experiment_a.yaml` | None (baseline) | `enforce_eager=True`, BF16, no caching |
| **B** | `experiment_b.yaml` | Prefix sharing | `enable_prefix_caching=True` |
| **C** | `experiment_c.yaml` | FP8 quantization | `kv_cache_dtype=fp8_e4m3` |
| **D** | `experiment_d.yaml` | APC + FP8 (3B) | Combined B+C on Qwen2.5-Coder-3B-Instruct |
| **E** | `experiment_e.yaml` | SGLang multi-turn | Multi-turn agent loop only (no APC/FP8) |
| **F** | `experiment_f.yaml` | SGLang multi-turn + APC + FP8 | Full stack — iterative self-correction with all optimisations |

Metrics collected per experiment: rollout wall-clock time, tokens/sec, peak GPU memory, cache hit rate, reward trajectory, and pass@1.

## Hardware

Any NVIDIA GPU with **>= 24 GB VRAM** and **compute capability >= 8.9** (Ada/Hopper). FP8 experiments (C, D, F) require Hopper or newer.

Tested on: RTX 4090, A100-80GB, H100-80GB.

## Deployment Options

| Path | Directory | Use case |
|------|-----------|----------|
| **Cloud VM** (primary) | `cloud/` | Any cloud provider with Ada/Hopper GPUs |
| **PSC Bridges-2** (side track) | `psc/` | Slurm-based HPC with H100 partition |

See [`cloud/README.md`](cloud/README.md) for cloud setup and [`psc/README.md`](psc/README.md) for PSC instructions.

## Quick Start

End-to-end on a fresh GPU VM:

```bash
# 1. First-time setup (creates venv, installs deps, pulls model + data)
./cloud/setup.sh

# 2. Train + eval one experiment. Results land in
#    results/<experiment>/<run_id>/ with train.log + metadata.json + evals/.
export PROJECT_ROOT=$(pwd) HF_HOME=$HOME/hf_cache
./scripts/run_and_publish.sh experiment_a --steps 200

# 3. Generate poster figures from accumulated results
python scripts/generate_figures.py --runs-dir results --out figures
```

Optional S3 backup — set `THINKING_RL_S3_BACKUP=s3://bucket/prefix` before
step 2 and `run_and_publish.sh` will `aws s3 sync` each run directory after
eval.

### Hydra Overrides

verl configs live in `configs/verl/` and use Hydra. Override any parameter from the command line:

```bash
./scripts/run_experiment.sh experiment_a -- trainer.total_epochs=1 actor_rollout_ref.rollout.n=2
```

## Project structure

```
cloud/
  setup.sh                     ← cloud VM first-time setup
  README.md                    ← cloud deployment guide
  requirements.lock.txt        ← pinned pip dependencies (generated)

psc/
  build_singularity.sh         ← build Singularity container for Bridges-2
  run_h100.sh                  ← Slurm job script for H100 partition
  setup_conda.sh               ← conda env setup for PSC
  README.md                    ← PSC deployment guide

configs/verl/
  base.yaml                    ← base verl GRPO config (3B model, MBPP)
  experiment_a.yaml            ← baseline: no KV cache optimisations
  experiment_b.yaml            ← + Automatic Prefix Caching (vLLM APC)
  experiment_c.yaml            ← + FP8 KV cache quantization
  experiment_d.yaml            ← APC + FP8 on 3B model
  experiment_e.yaml            ← SGLang multi-turn only
  experiment_f.yaml            ← SGLang multi-turn + APC + FP8 (full stack)

reward/
  thinking_reward.py           ← verl-compatible combined reward
  multi_turn_reward.py         ← multi-turn reward with partial correctness

scripts/
  run_experiment.sh            ← hardware-agnostic launcher with GPU auto-detection
  run_and_publish.sh           ← train + eval all checkpoints, optional S3 backup
  eval_correctness.py          ← post-hoc strict pass@1 evaluation
  generate_figures.py          ← poster figures from results/
  preprocess_data.py           ← MBPP → Parquet for verl

src/thinking_rl/
  data.py                      ← SYSTEM_PROMPT constant
  rewards.py                   ← format, correctness, length, substance guard
  logging.py                   ← RunLogger for per-step JSONL
  verl_callback.py             ← verl metric bridge

tests/
  test_verl_reward.py          ← reward function tests
  test_multi_turn_reward.py    ← multi-turn reward tests
  test_preprocess.py           ← data preprocessing tests
```

## Architecture

```mermaid
flowchart TB
    subgraph ROLLOUT[Rollout Phase - 75-86% of training time]
        direction TB
        BATCH[Batch of coding prompts]

        subgraph PREFIX_SHARING[Prefix Sharing]
            PREFILL[Prefill prompt once]
            FP8_Q[FP8 Quantize KV]
            STORE[Store in PrefixCacheStore]
            PREFILL --> FP8_Q
            FP8_Q --> STORE
        end

        subgraph GRPO_GROUP[GRPO Group - N completions per prompt]
            C1[Completion 1: full decode]
            CN[Completions 2..N: reuse prefix KV]
        end

        subgraph AGENT_LOOP[Multi-Turn Agent Loop]
            GENERATE[Generate response]
            EXTRACT[Extract code]
            PIN_KV[TTL-pin KV cache]
            SANDBOX[Execute in sandbox]
            PASS{Pass?}
            RESUME[Resume from warm KV]
            GENERATE --> EXTRACT
            EXTRACT --> PIN_KV
            PIN_KV --> SANDBOX
            SANDBOX --> PASS
            PASS -- Fail --> RESUME
            RESUME --> GENERATE
        end

        BATCH --> PREFILL
        STORE --> C1
        STORE --> CN
        C1 --> GENERATE
        CN --> GENERATE
        PASS -- Pass or max turns --> TRAJ[Collect trajectories]
    end

    subgraph OFFLOAD_PHASE[Phase Transition]
        OFFLOAD_CPU[Offload per-request KV to CPU]
        KEEP_GPU[Shared prefixes stay on GPU]
    end

    subgraph REWARD[Reward Computation]
        direction TB
        FMT[Format x0.1]
        COR[Correctness x0.9]
        LEN[Length penalty]
        FMT --> WSUM[Weighted sum]
        COR --> WSUM
        LEN --> WSUM
        WSUM --> CLIP[Clip to -5, 5]
    end

    subgraph TRAINING[GRPO Training Update]
        ADV[Group-relative advantages]
        KL[KL penalty vs frozen reference]
        LORA[Update LoRA adapters]
        FLUSH[Flush stale KV]
        ADV --> KL
        KL --> LORA
        LORA --> FLUSH
    end

    TRAJ --> OFFLOAD_CPU
    OFFLOAD_CPU --> KEEP_GPU
    KEEP_GPU --> FMT
    KEEP_GPU --> COR
    KEEP_GPU --> LEN
    CLIP --> ADV
    FLUSH -- Restore prefixes to GPU --> BATCH

    style FP8_Q fill:#2d6a4f,color:#fff
    style STORE fill:#2d6a4f,color:#fff
    style CN fill:#2d6a4f,color:#fff
    style PIN_KV fill:#2d6a4f,color:#fff
    style RESUME fill:#2d6a4f,color:#fff
    style OFFLOAD_CPU fill:#2d6a4f,color:#fff
    style KEEP_GPU fill:#2d6a4f,color:#fff
    style CLIP fill:#1e3a5f,color:#fff
    style KL fill:#1e3a5f,color:#fff
```

## Model

All experiments use **Qwen2.5-Coder-3B-Instruct**. To swap models, edit the `model.path` field in any config YAML or pass it as a CLI override:

```bash
./scripts/run_experiment.sh experiment_a -- actor_rollout_ref.model.path=Qwen/Qwen2.5-Coder-1.5B-Instruct
```

## Adding reward functions

Add a function to `src/thinking_rl/rewards.py`, then update the verl wrapper in `reward/thinking_reward.py` to include it in the weighted combination. The verl config points to the reward function via `custom_reward_function.path` and `custom_reward_function.name`.

## References

- Li et al. "Continuum: Efficient Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live." arXiv:2511.02230, 2025.
- "KVFlow: Workflow-Aware KV Cache Eviction for Multi-Agent Systems." NeurIPS 2025.
- Cheng et al. "LMCache: Efficient KV Cache Layer for LLM Inference." arXiv:2510.09665, 2025.
- Sheng et al. "HybridFlow: A Flexible and Efficient RLHF Framework." EuroSys 2025.
- NVIDIA. "Optimizing Inference with NVFP4 KV Cache." Developer Blog, Dec 2025.
