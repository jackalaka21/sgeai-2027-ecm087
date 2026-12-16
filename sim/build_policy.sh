#!/usr/bin/env bash
# Build our policy image (sim/Dockerfile) on this PC.
#
#   bash sim/build_policy.sh
#       dev image ecm087-policy:dev: no model inside; sim/run_policy.sh runs this repo's code in it
#   bash sim/build_policy.sh submit <policy_type> <checkpoint> [n_action_steps] [tag]
#       submission image ecm087-submission:<tag>: the checkpoint and the tokenizer inside, runs offline.
#       <checkpoint> is hf://<org>/<repo>/<subfolder> or a local folder, like --checkpoint of policy_server.py.
#       n_action_steps: actions per re-plan (0 = the checkpoint's own). Examples:
#   bash sim/build_policy.sh submit act hf://sgeaichallenge/ecm27_sim_track/checkpoint-50000/pretrained_model 1 baseline
#   bash sim/build_policy.sh submit pi05_subtask hf://sgeai-ecm087/ecm087-checkpoints/pi05-run2-subtask/030000/pretrained_model 25 v1
#
# Then test the submission image against the sim, exactly as built: bash sim/run_policy.sh --image ecm087-submission:<tag>
# Our private checkpoints and the gated PaliGemma tokenizer need an HF token: HF_TOKEN, or `hf auth login` on
# this PC. It reaches the build as a BuildKit secret, so it is not stored in the image.
set -euo pipefail
cd "$(dirname "$0")/.."
export DOCKER_BUILDKIT=1

if [ "${1:-dev}" = dev ]; then
  docker build -f sim/Dockerfile --target dev -t ecm087-policy:dev .
  echo "== built ecm087-policy:dev. Use it with: bash sim/run_policy.sh ..."
  exit 0
fi
if [ "$1" != submit ] || [ $# -lt 3 ]; then sed -n '2,12p' "$0"; exit 1; fi
TYPE=$2 CKPT=$3 N=${4:-0} TAG=${5:-latest}
case "$TYPE" in act|pi05|pi05_subtask) ;; *) echo "policy_type must be act, pi05 or pi05_subtask"; exit 1;; esac

LOCAL=()
if [[ "$CKPT" != hf://* ]]; then   # a local folder: handed to the build as the checkpoint_dir context
  [ -f "$CKPT/config.json" ] || { echo "$CKPT is not a checkpoint folder (no config.json)"; exit 1; }
  LOCAL=(--build-context "checkpoint_dir=$(cd "$CKPT" && pwd)"); CKPT=local
fi
TOKEN_FILE=${HF_HOME:-$HOME/.cache/huggingface}/token
if [ -z "${HF_TOKEN:-}" ] && [ -f "$TOKEN_FILE" ]; then HF_TOKEN=$(cat "$TOKEN_FILE"); export HF_TOKEN; fi
SECRET=()
if [ -n "${HF_TOKEN:-}" ]; then SECRET=(--secret "id=hf_token,env=HF_TOKEN")
else echo "NOTE: no HF token found: only public checkpoints, and no pi0.5 (its tokenizer is gated)"; fi

docker build -f sim/Dockerfile --target submission ${SECRET[@]+"${SECRET[@]}"} ${LOCAL[@]+"${LOCAL[@]}"} \
  --build-arg POLICY_TYPE="$TYPE" --build-arg CHECKPOINT="$CKPT" --build-arg N_ACTION_STEPS="$N" \
  -t "ecm087-submission:$TAG" .
echo "== built ecm087-submission:$TAG ($(docker image inspect -f '{{.Size}}' "ecm087-submission:$TAG" | awk '{printf "%.1f GB", $1/1e9}'))"
echo "   Test it, exactly as built, against the running sim: bash sim/run_policy.sh --image ecm087-submission:$TAG"
