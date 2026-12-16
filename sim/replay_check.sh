#!/usr/bin/env bash
# Timing test (see sim/replay_check.py): replay a demo in the running sim at 1 and 2 sim steps per frame.
# Start the sim first (bash sim/run_sim.sh in another terminal); it exits when this finishes.
# Runs in our policy container (sim/run_policy.sh). The demo is downloaded once to sim/eval_result/.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f sim/eval_result/replay_episode.npz ] ||
  bash sim/run_policy.sh python sim/replay_check.py extract --out sim/eval_result/replay_episode.npz
exec bash sim/run_policy.sh python sim/replay_check.py replay --npz sim/eval_result/replay_episode.npz "$@"
