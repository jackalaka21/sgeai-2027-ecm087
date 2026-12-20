#!/usr/bin/env bash
# One-time setup on the 5060 Ti PC: download the organisers' sim Docker image and load it into Docker.
# Safe to re-run: skips the download / load if already done.
#
#   bash sim/setup_sim.sh
#   SIM_DL=/big/disk/sim KEEP_TAR=1 bash sim/setup_sim.sh   # other download folder / keep the 16 GB archive
#
# Needs: native Linux (not WSL2: the sim needs Vulkan) with Docker + NVIDIA Container Toolkit, an NVIDIA driver, the `hf` CLI
# (pip install -U huggingface_hub), and ~70 GB free (16 GB archive + ~53 GB loaded image).
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE=robofinals:ecm2027-chamber-service-1fd0e3ea9
REPO=sgeaichallenge/ecm2027_sim_data
SUB=docker/chamber_service/1fd0e3ea9
TAR=robofinals_ecm2027-chamber-service-1fd0e3ea9.tar.gz
SIM_DL=${SIM_DL:-$HOME/ecm2027_sim_data}

echo "== checks"
uname -a
command -v docker >/dev/null || { echo "Docker is not installed"; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: install the NVIDIA driver"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
docker info >/dev/null 2>&1 || { echo "Docker isn't running, or this user can't use it (try: sudo usermod -aG docker \$USER, then log in again)"; exit 1; }
grep -qi nvidia <<<"$(docker info 2>/dev/null)" || echo "WARNING: no NVIDIA runtime listed in 'docker info'; install the NVIDIA Container Toolkit if the GPU test below fails"

if docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "== image $IMAGE is already loaded, skipping download"
else
  ROOT=$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
  echo "free space: download folder $(df -h --output=avail "$(dirname "$SIM_DL")" | tail -1), Docker ($ROOT) $(df -h --output=avail "$ROOT" 2>/dev/null | tail -1)"

  if [ ! -f "$SIM_DL/$SUB/$TAR" ]; then
    command -v hf >/dev/null || { echo "hf CLI not found: pip install -U huggingface_hub"; exit 1; }
    echo "== downloading the sim image (~16 GB) to $SIM_DL"
    hf download "$REPO" --repo-type dataset --include "$SUB/*" --local-dir "$SIM_DL"
  fi

  echo "== verifying checksum (takes a few minutes)"
  (cd "$SIM_DL/$SUB" && sha256sum -c "$TAR.sha256")

  echo "== loading into Docker (takes a while; ~53 GB once loaded)"
  docker load -i "$SIM_DL/$SUB/$TAR"   # a 'docker save' archive: load, not import
  [ "${KEEP_TAR:-0}" = 1 ] || { echo "deleting the archive to free 16 GB (KEEP_TAR=1 keeps it)"; rm -f "$SIM_DL/$SUB/$TAR"; }
fi

echo "== GPU inside the sim container"
docker run --rm --gpus all --entrypoint nvidia-smi "$IMAGE" --query-gpu=name,memory.total --format=csv,noheader \
  || { echo "GPU not visible in Docker: install/configure the NVIDIA Container Toolkit"; exit 1; }

echo "== done. Start the sim with: bash sim/run_sim.sh"
