#!/usr/bin/env bash
# Connection test (no model): from our policy container, connect to the running sim, reset once, print every
# observation key and shape, and save the camera images to sim/eval_result/. Start the sim first
# (bash sim/run_sim.sh in another terminal); it exits when this finishes, so start it again afterwards.
set -euo pipefail
cd "$(dirname "$0")/.."
exec bash sim/run_policy.sh python sim/check_sim.py --config sim/deploy.yaml --out sim/eval_result "$@"
