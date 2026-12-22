#!/usr/bin/env bash
# Run our policy code in its container, next to the running sim (start that first: bash sim/run_sim.sh).
#
#   bash sim/run_policy.sh                                       # python sim/policy_server.py (settings: sim/deploy.yaml)
#   bash sim/run_policy.sh python sim/policy_server.py --episodes 3
#   bash sim/run_policy.sh bash                                  # a shell inside the container
#   bash sim/run_policy.sh --image ecm087-submission:v2          # a submission image exactly as built, against
#                                                                 # a gRPC sim (GRPC=1 bash sim/run_sim.sh)
#
# Default image: ecm087-policy:dev (bash sim/build_policy.sh), with this repo mounted at /app, so it runs the
# code as it is in this folder. hf://... checkpoints are cached in ~/.cache/ecm087-policy-hf; ours are private
# and need HF_TOKEN (or `hf auth login` on this PC). Logs and images land in sim/eval_result/.
#
# Why a container: the sim sends its camera images as PyTorch shared-memory tensors, whose file handles come
# through a socket in the sim's temp folder. The receiving process must see that folder at the same path and
# run as root like the sim, so sim/run_sim.sh and this script both use /tmp/ecm087-ipc as TMPDIR.
# DOCKER_ARGS="..." adds docker run options (tests only).
set -euo pipefail
cd "$(dirname "$0")/.."

IPC_DIR=/tmp/ecm087-ipc
HF_CACHE=$HOME/.cache/ecm087-policy-hf
mkdir -p "$IPC_DIR" sim/eval_result
if [ "${1:-}" = --image ]; then   # a submission image: its own code, model and command; offline, no token
  [ $# -ge 2 ] || { echo "usage: bash sim/run_policy.sh --image <image> [command...]"; exit 1; }
  IMAGE=$2; shift 2
  OPTS=(-v "$PWD/sim/eval_result:/app/sim/eval_result" -e ECM27_EVAL_ENDPOINT="${ECM27_EVAL_ENDPOINT:-127.0.0.1:50000}")
else
  IMAGE=ecm087-policy:dev
  [ $# -gt 0 ] || set -- python sim/policy_server.py
  mkdir -p "$HF_CACHE"
  if [ -z "${HF_TOKEN:-}" ] && [ -f "${HF_HOME:-$HOME/.cache/huggingface}/token" ]; then
    HF_TOKEN=$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token"); export HF_TOKEN
  fi
  OPTS=(-v "$PWD:/app" -e HF_HOME=/hf -v "$HF_CACHE:/hf")
  if [ -n "${HF_TOKEN:-}" ]; then OPTS+=(-e HF_TOKEN); fi
fi
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "No image $IMAGE: build it with bash sim/build_policy.sh"; exit 1; }
grep -qx ecm087-sim <<<"$(docker ps --format '{{.Names}}')" || echo "NOTE: the sim isn't running (start it with: bash sim/run_sim.sh)"
TTY=(); if [ -t 0 ] && [ -t 1 ]; then TTY=(-it); fi

set +e
# shellcheck disable=SC2086  # DOCKER_ARGS is split into words on purpose
docker run --rm --init ${TTY[@]+"${TTY[@]}"} --gpus all --network=host --ipc=host \
  -e TMPDIR="$IPC_DIR" -v "$IPC_DIR:$IPC_DIR" "${OPTS[@]}" -w /app ${DOCKER_ARGS:-} \
  "$IMAGE" "$@"
status=$?
set -e
# the container runs as root: give the files it wrote back to you
docker run --rm -v "$PWD/sim/eval_result:/x" --entrypoint chown "$IMAGE" -R "$(id -u):$(id -g)" /x >/dev/null 2>&1 || true
exit $status
