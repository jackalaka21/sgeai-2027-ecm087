#!/usr/bin/env bash
# Start the organisers' sim (unchanged) on the 5060 Ti PC. It then waits for a policy to connect on
# 127.0.0.1:50000 (authkey 'lightwheel'). Leave it running, and in a second terminal run e.g.
#   bash sim/check_sim.sh            # connection test: prints what the robot sees
#   python sim/policy_server.py      # our policy
# The repo is mounted in the container at /ecm087, so check_sim.sh can run inside it (see check_sim.py).
# Stop with Ctrl-C. When the policy closes the connection, the sim writes the score to
# sim/eval_result/chamber_service_metrics.json and exits.
#
#   bash sim/run_sim.sh
#   bash sim/run_sim.sh --some_extra_sim_flag   # extra flags go to the sim's env_server
#
# Needs a display (X11): the organisers did not validate headless mode. On a desktop, or WSL2 with
# WSLg, DISPLAY is already set. Run sim/setup_sim.sh first.
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE=robofinals:ecm2027-chamber-service-1fd0e3ea9
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "Image not loaded: run bash sim/setup_sim.sh first"; exit 1; }
[ -n "${DISPLAY:-}" ] || { echo "WARNING: DISPLAY is not set; the sim needs a display. Using :0"; export DISPLAY=:0; }
command -v xhost >/dev/null && xhost +local: >/dev/null 2>&1 || true   # let the container draw on this display

mkdir -p sim/eval_result
X_AUTH=()
[ -n "${XAUTHORITY:-}" ] && [ -f "$XAUTHORITY" ] && X_AUTH=(-e XAUTHORITY=/tmp/.Xauthority -v "$XAUTHORITY:/tmp/.Xauthority:ro")

echo "Starting the sim. It is ready when it says it is waiting for a policy (first start can take minutes)."
# Same flags as the organisers' deployment doc; launcher from the image's README.
exec docker run --rm -it --name ecm087-sim \
  --gpus all --ipc=host --network=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e DISPLAY="$DISPLAY" -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw ${X_AUTH[@]+"${X_AUTH[@]}"} \
  -v "$PWD/sim/eval_result:/workspace/eval_result" \
  -v "$PWD:/ecm087" \
  -w /workspace/robofinals \
  "$IMAGE" \
  bash scripts/run_eval_env.sh --eval_metrics_path=/workspace/eval_result/chamber_service_metrics.json "$@"
