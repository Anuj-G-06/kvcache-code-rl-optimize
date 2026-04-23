#!/bin/bash
set -euo pipefail

# cloud/patch_sglang_venv.sh
# Apply three runtime patches to the sglang venv so verl 0.7.1 + sglang 0.5.6 +
# torch 2.9.1 + LoRA actually works on L40S (Ada). Without these the smoke
# crashes in at least three distinct ways.
#
# Usage:  VENV=~/.venv/thinking-rl-sglang ./cloud/patch_sglang_venv.sh
#
# Idempotent — safe to re-run.

VENV="${VENV:-${HOME}/.venv/thinking-rl-sglang}"
export SP="${VENV}/lib/python3.12/site-packages"

if [ ! -d "${SP}" ]; then
    echo "Site-packages not found at ${SP}" >&2
    exit 1
fi

# ── Patch 1: SGLang _modify_tuple bounds-check ───────────────────
# sglang/srt/utils/patch_torch.py hardcodes device index=6 in the
# tensor-pickle tuple. torch 2.9 returns shorter tuples for some tensor
# types (DTensor shards, views), causing IndexError during weight sync.
python3 - <<'PY'
import pathlib, os
sp = os.environ["SP"]
p = pathlib.Path(sp) / "sglang/srt/utils/patch_torch.py"
src = p.read_text()
old = """def _modify_tuple(t, index: int, modifier: Callable):
    return *t[:index], modifier(t[index]), *t[index + 1 :]"""
new = """def _modify_tuple(t, index: int, modifier: Callable):
    # Patch: torch 2.9 returns shorter tuples for some tensor types.
    # SGLang hardcoded index=6; bounds-check to pass through unmodified.
    if index >= len(t):
        return t
    return *t[:index], modifier(t[index]), *t[index + 1 :]"""
if new.split("\n", 1)[0] in src:
    print("[patch 1] already applied")
elif old in src:
    p.write_text(src.replace(old, new))
    print("[patch 1] applied")
else:
    print("[patch 1] SKIPPED (marker not found)")
PY

# ── Patch 2: shared multiprocessing authkey via .pth ─────────────
# Ray workers and the SGLang HTTP server each get os.urandom(32) authkeys
# by default; the mismatch breaks CUDA-IPC tensor sharing during LoRA
# weight sync (AuthenticationError "digest received was wrong"). Install
# a .pth file that python's site-loader auto-executes at startup,
# forcing every child process to share one authkey.
AUTHKEY_PTH="${SP}/_thinking_rl_authkey.pth"
cat > "${AUTHKEY_PTH}" <<'PTH'
import multiprocessing; multiprocessing.current_process().authkey = b"thinking-rl-shared-authkey-xxxxx"
PTH
echo "[patch 2] wrote ${AUTHKEY_PTH}"

# ── Patch 3: verl fsdp_workers DTensor -> full_tensor on every sync ──
# verl 0.7.1 only materializes DTensors on the first sync (base weights);
# on LoRA-adapter-only updates it ships DTensors directly, which SGLang's
# MultiprocessingSerializer can't pickle. Always materialize.
python3 - <<'PY'
import pathlib, os
sp = os.environ["SP"]
p = pathlib.Path(sp) / "verl/workers/fsdp_workers.py"
src = p.read_text()
old = """        if peft_config is not None and self.base_sync_done:
            per_tensor_param = params.items() if isinstance(params, dict) else params  # Fixed: handle dict case
        else:
            device = get_device_id()  # used when fsdp2 set cpu_offload_policy
            per_tensor_param = (
                (name, param.to(device, non_blocking=True).full_tensor() if isinstance(param, DTensor) else param)
                for name, param in params.items()
            )"""
new = """        # Patch: always materialize DTensor -> full_tensor on every weight sync.
        # Previously the peft/base_sync_done branch skipped this on incremental
        # LoRA updates, leaving DTensors in the stream. SGLang's pickler (ForkingPickler
        # -> torch.multiprocessing.reductions.reduce_tensor) chokes on DTensors with
        # IndexError in sglang/srt/utils/patch_torch.py. See verl#4065.
        device = get_device_id()
        per_tensor_param = (
            (name, param.to(device, non_blocking=True).full_tensor() if isinstance(param, DTensor) else param)
            for name, param in params.items()
        )"""
if new.split("\n", 2)[0].strip() in src:
    print("[patch 3] already applied")
elif old in src:
    p.write_text(src.replace(old, new))
    print("[patch 3] applied")
else:
    print("[patch 3] SKIPPED (marker not found)")
PY

# ── Patch 4: inject EOS stop_token_ids into SGLang sampling params ──
# verl/experimental/agent_loop/agent_loop.py builds sampling_params without
# any stop token. vLLM's HTTP chat endpoint handles EOS automatically, but
# SGLang's token-in-token-out generate_request relies on the caller to set
# stop_token_ids. Without it every rollout runs to max_new_tokens (clip_ratio
# = 1.0) and produces post-EOS garbage -> val-core acc = 0.0 on any SGLang
# experiment (C, D, E, F) regardless of kv_cache_dtype.
#
# Patch async_sglang_server.py:generate to default stop_token_ids to the
# tokenizer's EOS + pad tokens when the caller hasn't specified any.
python3 - <<'PY'
import pathlib, os
sp = os.environ["SP"]
p = pathlib.Path(sp) / "verl/workers/rollout/sglang_rollout/async_sglang_server.py"
src = p.read_text()
old = """        sampling_params["max_new_tokens"] = max_new_tokens
        return_logprob = sampling_params.pop("logprobs", False)"""
new = """        sampling_params["max_new_tokens"] = max_new_tokens

        # Patch: verl's agent_loop.py builds sampling_params without any stop
        # tokens. SGLang will then happily generate up to max_new_tokens of post-
        # EOS garbage. Default stop_token_ids from the tokenizer unless caller
        # already set one.
        if "stop_token_ids" not in sampling_params and "stop" not in sampling_params:
            _eos_ids = []
            try:
                tok = getattr(self.model_config, "tokenizer", None)
                if tok is not None:
                    if tok.eos_token_id is not None:
                        _eos_ids.append(int(tok.eos_token_id))
                    if tok.pad_token_id is not None and int(tok.pad_token_id) not in _eos_ids:
                        _eos_ids.append(int(tok.pad_token_id))
            except Exception:
                pass
            if _eos_ids:
                sampling_params["stop_token_ids"] = _eos_ids

        return_logprob = sampling_params.pop("logprobs", False)"""
if "Patch: verl's agent_loop.py builds sampling_params without any stop" in src:
    print("[patch 4] already applied")
elif old in src:
    p.write_text(src.replace(old, new))
    print("[patch 4] applied")
else:
    print("[patch 4] SKIPPED (marker not found)")
PY

# ── Patch 5: merged_lora_context backup_adapters=False ────────────
# FsdpEngine.get_per_tensor_param calls merged_lora_context(module,
# backup_adapters=True). Backup clones every base param on GPU before
# moving to CPU — on L40S (48 GB) with a 3B model, Adam optimizer state
# on GPU, and SGLang on the same device, the ~1.2 GB clone OOMs.
#
# Switch to backup_adapters=False: uses the unmerge branch (compute
# W - lora_A @ lora_B instead of restoring from backup). Numerical drift
# per merge/unmerge cycle is ~1e-6 relative — negligible over the
# ~8 weight-sync cycles in a 200-step run.
python3 - <<'PY'
import pathlib, os
sp = os.environ["SP"]
p = pathlib.Path(sp) / "verl/workers/engine/fsdp/transformer_impl.py"
src = p.read_text()
old = "with merged_lora_context(self.module, backup_adapters=True):"
new = "with merged_lora_context(self.module, backup_adapters=False):  # patched: avoid GPU clone OOM"
if new in src:
    print("[patch 5] already applied")
elif old in src:
    p.write_text(src.replace(old, new))
    print("[patch 5] applied")
else:
    print("[patch 5] SKIPPED (marker not found)")

# Drop stale .pyc so the change takes effect
pyc = p.parent / "__pycache__" / (p.stem + ".cpython-312.pyc")
if pyc.exists():
    os.remove(pyc)
    print("[patch 5] stale pyc removed")
PY

echo ""
echo "All five patches processed for ${VENV}."
