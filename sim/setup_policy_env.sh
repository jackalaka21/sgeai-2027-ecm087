#!/usr/bin/env bash
# One-time setup on the 5060 Ti PC: Python env for sim/policy_server.py (PyTorch + LeRobot 0.6.1 + our plugin).
# Re-running is harmless.
#
#   bash sim/setup_policy_env.sh
#   source ~/ecm087-venv/bin/activate     # then: python sim/policy_server.py ...
#
# The RTX 5060 Ti is a Blackwell GPU (sm_120): it needs PyTorch built for CUDA 12.8 and an NVIDIA driver >= 570.
set -euo pipefail
cd "$(dirname "$0")/.."

VENV=${VENV:-$HOME/ecm087-venv}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.12
uv pip install --python "$VENV/bin/python" -q torch torchvision --index-url "$TORCH_INDEX"
uv pip install --python "$VENV/bin/python" -q "lerobot[pi,peft]==0.6.1" "av>=15,<16" "packaging>=24.2,<26" pyyaml pillow
uv pip install --python "$VENV/bin/python" -q --no-deps -e lerobot_plugin/lerobot_policy_pi05_subtask

"$VENV/bin/python" - <<'PY'
import torch, lerobot, lerobot_policy_pi05_subtask
from importlib.metadata import version
print("torch", torch.__version__, "| cuda ok:", torch.cuda.is_available(), "| lerobot", version("lerobot"))
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0), "| compute capability", torch.cuda.get_device_capability(0))
    torch.zeros(1, device="cuda") + 1   # fails here if this PyTorch build doesn't support the GPU
    print("GPU test: OK")
PY
echo "== done. Activate with: source $VENV/bin/activate"
echo "   For our private checkpoints on HF, set HF_TOKEN (read access to sgeai-ecm087)."
