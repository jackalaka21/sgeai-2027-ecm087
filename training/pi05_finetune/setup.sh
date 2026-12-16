#!/usr/bin/env bash
# One-time setup of a RunPod GPU pod for pi0.5 training (re-run after a pod restart is harmless).
#
# Pod:   1x A100 80GB (40GB works with LoRA), any RunPod PyTorch/CUDA template,
#        Secure Cloud, Container Disk = 300 GB, Volume Disk = 0, no network volume.
#        Disk use: raw + merged videos ~90 GB each during data prep (raw is deleted afterwards),
#        venv + caches + pi05_base ~30 GB, newest checkpoint + optimizer state ~50 GB (older ones
#        are deleted once uploaded to HF). Peak ~210 GB.
# WARNING: the container disk is ERASED when the pod is stopped, not only when it is terminated.
#        Do not press Stop mid-run. When done, wait for the last "uploaded checkpoint" log line, then Terminate.
#        A new pod re-downloads the data (~1-2 h).
# Secret: set HF_TOKEN (a WRITE token with access to the sgeai-ecm087 org) in the pod's env.
#
#   cd /workspace && git clone <this repo> sgeai-2027-ecm087 && cd sgeai-2027-ecm087
#   git checkout chengyee/feat/data_labelling
#   bash training/pi05_finetune/setup.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

WS=${WS:-/workspace}
VENV=$WS/venv
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}   # needs NVIDIA driver >= 570
export HF_HOME=$WS/hf_cache UV_CACHE_DIR=$WS/uv_cache

echo "== GPU =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "$MEM_MB" -lt 70000 ]; then echo "NOTE: <80 GB GPU -> train_pi05.sh will use MODE=lora"; fi
mkdir -p "$WS"; df -h "$WS" | tail -1
FREE_GB=$(df -BG --output=avail "$WS" | tail -1 | tr -dc 0-9)
[ "$FREE_GB" -ge 250 ] || echo "WARNING: only ${FREE_GB} GB free in $WS; data prep peaks at ~210 GB (set Container Disk = 300 GB)"

echo "== system packages =="
MISSING=""; for c in ffmpeg tmux jq git curl; do command -v $c >/dev/null || MISSING="$MISSING $c"; done
if [ -n "$MISSING" ]; then echo "installing:$MISSING"; apt-get update -qq && apt-get install -y -qq $MISSING >/dev/null; fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

echo "== python env ($VENV, Python 3.12) =="
[ -x "$VENV/bin/python" ] || uv venv "$VENV" --python 3.12
# Pinned to the newest torch LeRobot 0.6.1 accepts (<2.12). Unpinned, a newer torch from TORCH_INDEX would be
# replaced by the next command with PyPI's 2.11, a CUDA 13 build that needs a newer driver than most pods have.
uv pip install --python "$VENV/bin/python" -q torch==2.11.0 torchvision==0.26.0 --index-url "$TORCH_INDEX"
uv pip install --python "$VENV/bin/python" -q "lerobot[pi,dataset,training,peft]==0.6.1" \
    "av>=15,<16" "packaging>=24.2,<26" h5py pandas
# our pi05_subtask policy (LeRobot plugin, found automatically by lerobot-train)
uv pip install --python "$VENV/bin/python" -q --no-deps -e lerobot_plugin/lerobot_policy_pi05_subtask
"$VENV/bin/python" -c "import torch, lerobot; from importlib.metadata import version as v; \
print('torch', torch.__version__, '(CUDA', torch.version.cuda, ') | lerobot', v('lerobot')); \
assert torch.cuda.is_available(), 'torch cannot see the GPU: driver too old for cu128? retry with TORCH_INDEX=https://download.pytorch.org/whl/cu126'; \
x = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16); print('GPU matmul ok:', (x @ x).shape, torch.cuda.get_device_name())"

echo "== Hugging Face access =="
: "${HF_TOKEN:?set HF_TOKEN (write token with sgeai-ecm087 access) in the pod environment}"
"$VENV/bin/hf" auth whoami
"$VENV/bin/python" - <<'EOF'
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download
AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")   # gated: accept the licence on HF first
print("PaliGemma tokenizer: OK")
snapshot_download("lerobot/pi05_base")
print("lerobot/pi05_base: downloaded")
EOF
echo "== setup done. Next: tmux new -s train ; bash training/pi05_finetune/train_pi05.sh =="
