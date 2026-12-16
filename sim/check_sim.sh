#!/usr/bin/env bash
# Connection test, run inside the running sim container (started by sim/run_sim.sh, which mounts this repo
# at /ecm087). Prints the observation keys and shapes and saves the camera images to sim/eval_result/.
set -euo pipefail
docker ps --format '{{.Names}}' | grep -qx ecm087-sim || { echo "The sim isn't running: start it with bash sim/run_sim.sh"; exit 1; }
exec docker exec -it -w /ecm087 ecm087-sim python sim/check_sim.py --config sim/deploy.yaml --out sim/eval_result "$@"
