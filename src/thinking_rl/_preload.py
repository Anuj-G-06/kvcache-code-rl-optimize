"""Loaded by PYTHONSTARTUP before verl runs. Applies logging patch."""
import sys
import os

src_dir = os.path.join(os.environ.get("PROJECT_ROOT", "."), "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

try:
    from thinking_rl.verl_patch import apply_patch
    apply_patch()
except Exception as e:
    print(f"[thinking_rl] verl patch skipped: {e}")
