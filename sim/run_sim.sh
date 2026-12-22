#!/usr/bin/env bash
# Start the organisers' sim (unchanged) on the 5060 Ti PC. It then waits for a policy to connect on
# 127.0.0.1:50000 (authkey 'lightwheel'). Leave it running, and in a second terminal run e.g.
#   bash sim/check_sim.sh            # connection test: prints what the robot sees
#   bash sim/run_policy.sh           # our policy (sim/policy_server.py, in our policy container)
# Stop with Ctrl-C. When the policy closes the connection, the sim writes the score to
# sim/eval_result/chamber_service_metrics.json and exits.
# Its temp folder is /tmp/ecm087-ipc on this PC (TMPDIR), shared with our policy container: the sim's camera
# tensors reach the policy through a socket in there (see sim/run_policy.sh).
#
#   bash sim/run_sim.sh
#   bash sim/run_sim.sh --some_extra_sim_flag   # extra flags go to the sim's env_server
#   GRPC=1 bash sim/run_sim.sh                  # the leaderboard's gRPC protocol, for a submission image
#                                               # (sim/grpc_client.py); settings in sim/chamber_server.json
#
# Needs a display (X11): the organisers did not validate headless mode. Native Linux only: WSL2 fails
# because the sim needs Vulkan, and NVIDIA Vulkan does not work inside WSL. Run sim/setup_sim.sh first.
set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE=robofinals:ecm2027-chamber-service-1fd0e3ea9
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "Image not loaded: run bash sim/setup_sim.sh first"; exit 1; }
[ -n "${DISPLAY:-}" ] || { echo "WARNING: DISPLAY is not set; the sim needs a display. Using :0"; export DISPLAY=:0; }
command -v xhost >/dev/null && xhost +local: >/dev/null 2>&1 || true   # let the container draw on this display

IPC_DIR=/tmp/ecm087-ipc   # shared with sim/run_policy.sh
mkdir -p sim/eval_result "$IPC_DIR"
X_AUTH=()
[ -n "${XAUTHORITY:-}" ] && [ -f "$XAUTHORITY" ] && X_AUTH=(-e XAUTHORITY=/tmp/.Xauthority -v "$XAUTHORITY:/tmp/.Xauthority:ro")

PROTO=()
if [ "${GRPC:-0}" = 1 ]; then
  docker run --rm --entrypoint "" "$IMAGE" test -f /workspace/robofinals/robofinals/distributed/grpc_policy.py || {
    echo "This sim image ($IMAGE) predates the gRPC policy protocol. Install the organisers' current sim"
    echo "(https://github.com/rocochallenge/ecm2027_sim_track, 'Evaluator: install and run the simulator') to test a submission image."
    exit 1; }
  PROTO=(--remote_protocol=grpc --ipc_host=127.0.0.1 --ipc_port=50000 --eval_env_config=/workspace/ecm087/chamber_server.json)
fi

echo "Starting the sim. It is ready when it says it is waiting for a policy (first start can take minutes)."
# Same flags as the organisers' deployment doc; launcher from the image's README.
# The image's entrypoint is /bin/bash, so clear it (--entrypoint ""); otherwise the command runs as `bash bash ...` and fails.
exec docker run --rm -it --name ecm087-sim \
  --gpus all --ipc=host --network=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e DISPLAY="$DISPLAY" -e NVIDIA_VISIBLE_DEVICES=all -e NVIDIA_DRIVER_CAPABILITIES=all \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw ${X_AUTH[@]+"${X_AUTH[@]}"} \
  -e TMPDIR="$IPC_DIR" -v "$IPC_DIR:$IPC_DIR" \
  -v "$PWD/sim/eval_result:/workspace/eval_result" \
  -v "$PWD/sim/chamber_server.json:/workspace/ecm087/chamber_server.json:ro" \
  -w /workspace/robofinals --entrypoint "" \
  "$IMAGE" \
  bash scripts/run_eval_env.sh --eval_metrics_path=/workspace/eval_result/chamber_service_metrics.json ${PROTO[@]+"${PROTO[@]}"} "$@"
