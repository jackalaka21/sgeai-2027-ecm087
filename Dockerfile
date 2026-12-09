# Offline submission container for Team ECM-087 (SG EAI Challenge ECM 2027)
# Policy container does NOT require Isaac Sim; it connects to the simulator container via IPC.
#
# Build with BuildKit secret (so HF token is NEVER stored in image layers):
#   DOCKER_BUILDKIT=1 docker build \
#     --secret id=hf_token,env=HF_TOKEN \
#     --build-arg HF_MODEL_REPO=sgeai-ecm087/ecm087-checkpoints \
#     --build-arg HF_SUBFOLDER=act-finetune-batch1-smoke/005000/pretrained_model \
#     -t ecm087-submission:v1 .

FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install runtime dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Bake model weights into /app/checkpoints/model at build time
ARG HF_MODEL_REPO=sgeaichallenge/ecm27_sim_track
ARG HF_SUBFOLDER=checkpoint-50000/pretrained_model

RUN --mount=type=secret,id=hf_token,required=false \
    python -c "import os, shutil; from pathlib import Path; from huggingface_hub import snapshot_download; \
    tok_file = Path('/run/secrets/hf_token'); \
    token = tok_file.read_text().strip() if tok_file.exists() else None; \
    tmp = Path('/tmp/hf_ckpt'); \
    snapshot_download(repo_id='${HF_MODEL_REPO}', repo_type='model', allow_patterns=['${HF_SUBFOLDER}/*'], local_dir=tmp, token=token); \
    dst = Path('/app/checkpoints/model'); \
    dst.parent.mkdir(parents=True, exist_ok=True); \
    shutil.copytree(tmp / '${HF_SUBFOLDER}', dst); \
    shutil.rmtree(tmp)"

# Copy policy code and deployment configs
COPY configs/ /app/configs/
COPY src/ /app/src/

# Enforce strict offline mode at runtime (competition disables internet access)
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

CMD ["python", "src/policy_server.py", "--config", "configs/deploy_act.yaml"]
