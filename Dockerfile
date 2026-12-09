# Offline submission container template for SG EAI Challenge (ECM 2027)
# Refer to `sgeaichallenge/ecm2027_sim_data/docker/chamber_service/` for exact
# entrypoint and simulator interface requirements.

FROM pytorch/pytorch:2.4.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy policy code and baked-in model weights (must run with --network none)
COPY src/ /app/src/
# COPY checkpoints/your_final_model /app/checkpoints/model

CMD ["python", "src/policy_server.py"]
