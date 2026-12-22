# ECM-087 policy image: our policy in its own container, next to the organisers' sim.
# Python 3.12, PyTorch 2.11 for CUDA 12.8 (the RTX 5060 Ti needs >= 12.8), LeRobot 0.6.1, our pi05_subtask plugin.
# No Isaac Sim inside.
#
# Build from the repo root with sim/build_policy.sh. Two targets:
#   dev         no model, no code: sim/run_policy.sh mounts this repo into it and runs the code from here
#   submission  (default) one checkpoint, optional per-subtask adapters and the PaliGemma tokenizer baked in.
#               Entrypoint sim/grpc_client.py, no arguments: the leaderboard's gRPC protocol. The evaluator
#               runs it with -e ECM27_EVAL_ENDPOINT=<host:port> on its network, and --gpus.
#
# The dev image with sim/policy_server.py (older sim image's IPC protocol) needs (sim/run_policy.sh does it):
#   --network=host     the sim listens on 127.0.0.1:50000
#   -e TMPDIR=/tmp/ecm087-ipc -v /tmp/ecm087-ipc:/tmp/ecm087-ipc, and the same in the sim container:
#                      the sim's camera tensors arrive through a socket in the sim's temp folder
#   --gpus all         otherwise the model runs on the CPU

FROM python:3.12-slim AS dev
ENV PYTHONUNBUFFERED=1 UV_SYSTEM_PYTHON=1 UV_LINK_MODE=copy
# the CUDA wheels are several GB: fewer parallel downloads and a long timeout, or slow links time out
ENV UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=3
RUN pip install --no-cache-dir uv
# torch first, from the CUDA index, pinned to the newest version LeRobot 0.6.1 accepts (see training/pi05_finetune/setup.sh)
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install torch==2.11.0 torchvision==0.26.0 --index-url "$TORCH_INDEX"
COPY sim/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv uv pip install -r /tmp/requirements.txt
COPY lerobot_plugin/lerobot_policy_pi05_subtask /opt/lerobot_policy_pi05_subtask
RUN uv pip install --no-deps /opt/lerobot_policy_pi05_subtask
# fail the build if installing LeRobot replaced the torch build from TORCH_INDEX
RUN TORCH_INDEX="$TORCH_INDEX" python -c "import os, torch, lerobot, lerobot_policy_pi05_subtask; \
from importlib.metadata import version; want = '+' + os.environ['TORCH_INDEX'].rstrip('/').rsplit('/', 1)[-1]; \
print('torch', torch.__version__, '| lerobot', version('lerobot'), '| transformers', version('transformers')); \
assert torch.__version__.endswith(want), f'torch {torch.__version__} is not the {want} build'"
WORKDIR /app
CMD ["bash"]

# Empty unless sim/build_policy.sh is given a local checkpoint folder (--build-context checkpoint_dir=<folder>).
FROM scratch AS checkpoint_dir

FROM dev AS submission
# CHECKPOINT: hf://<org>/<repo>/<subfolder>, or "local" for the --build-context folder
ARG POLICY_TYPE=act
ARG CHECKPOINT=hf://sgeaichallenge/ecm27_sim_track/checkpoint-50000/pretrained_model
ARG N_ACTION_STEPS=0
# per-subtask LoRA adapters (pi05_subtask): "SUBTASK=hf://...;SUBTASK=hf://..." or empty
ARG ADAPTERS=""
ENV HF_HOME=/opt/hf
COPY sim/bake_model.py /app/sim/bake_model.py
# the HF token is a BuildKit secret: it is used during this step only and is not stored in the image
RUN --mount=type=bind,from=checkpoint_dir,target=/mnt/checkpoint_dir \
    --mount=type=secret,id=hf_token,required=false \
    python sim/bake_model.py bake --policy-type "$POLICY_TYPE" --checkpoint "$CHECKPOINT" \
        --local-dir /mnt/checkpoint_dir --out /opt/ckpt --adapters "$ADAPTERS"
COPY sim/ /app/sim/
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    POLICY_TYPE=$POLICY_TYPE N_ACTION_STEPS=$N_ACTION_STEPS
# with no internet: the config, pre/post-processors, tokenizer and adapters must load from the image alone
RUN python sim/bake_model.py verify --policy-type "$POLICY_TYPE" --out /opt/ckpt
# the evaluator starts the image with no arguments; CMD [] clears the dev stage's "bash"
ENTRYPOINT ["python", "-u", "sim/grpc_client.py"]
CMD []
