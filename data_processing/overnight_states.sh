#!/usr/bin/env bash
# Unattended overnight job: extract states -> label subtasks -> upload to HF.
#
#   tmux new -s overnight
#   bash data_processing/overnight_states.sh            # default: batch1 batch3 batch4 (batch2 is done)
#   (detach: Ctrl-b then d;  check later: tmux attach -t overnight  or  tail -f dataset/dataset_states/overnight.log)
#
# Safe to re-run at any time: every step resumes (finished episodes are skipped).
# If extraction fails (network drop, crash), it waits and retries, up to MAX_ROUNDS rounds.
set -uo pipefail

cd "$(dirname "$0")/.."
PY=.venv/bin/python
BATCHES=("${@:-batch1 batch3 batch4}")
read -r -a BATCHES <<< "${BATCHES[*]}"
OUT=dataset/dataset_states
LOG=$OUT/overnight.log
MAX_ROUNDS=${MAX_ROUNDS:-8}
WORKERS=${WORKERS:-6}
export HF_HUB_DOWNLOAD_TIMEOUT=60

mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# expected episode counts per batch (raw archives on HF)
count_expected() { $PY - "$@" <<'EOF'
import sys
from huggingface_hub import HfApi
api = HfApi()
n = 0
for b in sys.argv[1:]:
    n += sum(1 for f in api.list_repo_tree("sgeaichallenge/ecm2027_sim_data", repo_type="dataset",
             path_in_repo=f"Roco_ChamberTask/{b}") if f.path.endswith(".tar.gz"))
print(n)
EOF
}
count_done() { local n=0; for b in "${BATCHES[@]}"; do n=$((n + $(ls "$OUT/$b"/*.npz 2>/dev/null | grep -vc '\.part\.npz'))); done; echo $n; }

log "=== overnight start: batches ${BATCHES[*]} workers=$WORKERS ==="
getent hosts huggingface.co >/dev/null || log "WARNING: DNS can't resolve huggingface.co (will keep retrying)"

EXPECTED=""
for round in $(seq 1 "$MAX_ROUNDS"); do
  [ -z "$EXPECTED" ] && EXPECTED=$(count_expected "${BATCHES[@]}" 2>/dev/null)
  DONE=$(count_done)
  log "round $round: $DONE / ${EXPECTED:-?} episodes extracted"
  if [ -n "$EXPECTED" ] && [ "$DONE" -ge "$EXPECTED" ]; then break; fi
  $PY data_processing/extract_states.py --batches "${BATCHES[@]}" --workers "$WORKERS" --smallest-first --out "$OUT" \
      2>&1 | grep --line-buffered -v -i "unauthenticated\|warn" | tee -a "$LOG"
  DONE=$(count_done)
  if [ -n "$EXPECTED" ] && [ "$DONE" -ge "$EXPECTED" ]; then break; fi
  log "not complete yet ($DONE / ${EXPECTED:-?}); waiting 5 min before retrying"
  rm -rf "$OUT/_tmp"/*
  sleep 300
done
DONE=$(count_done)
log "extraction finished: $DONE / ${EXPECTED:-?} episodes"

# labelling (all batches present in dataset/dataset_states, incl. batch2)
for attempt in 1 2 3; do
  if $PY data_processing/label_subtasks.py 2>&1 | grep -v -i warn | tee -a "$LOG"; then break; fi
  log "labelling failed (attempt $attempt), retrying in 2 min"; sleep 120
done

# upload extracted states + labels to the private team dataset
for attempt in 1 2 3 4 5; do
  if $PY - <<'EOF' 2>&1 | grep -v -i "warn\|yaml" | tee -a "$LOG"; then break; fi
import collections, csv
from huggingface_hub import HfApi
api = HfApi(); r = "sgeai-ecm087/ecm087-states"
api.upload_folder(repo_id=r, repo_type="dataset", folder_path="dataset/dataset_states",
                  allow_patterns=["batch*/*.npz", "manifest.jsonl"], ignore_patterns=["*.part.npz", "_tmp/*"],
                  commit_message="Overnight: extracted states")
api.upload_file(repo_id=r, repo_type="dataset", path_or_fileobj="dataset/labels/subtask_boundaries.csv",
                path_in_repo="labels/subtask_boundaries.csv", commit_message="Overnight: labels")
rows = list(csv.DictReader(open("dataset/labels/subtask_boundaries.csv")))
c = collections.Counter(x["batch"] for x in rows); v = collections.Counter(x["batch"] for x in rows if x["valid"] == "1")
print("UPLOADED. labels per batch:", {b: f"{v[b]}/{c[b]} valid" for b in sorted(c)})
EOF
  log "upload failed (attempt $attempt), retrying in 5 min"; sleep 300
done
log "=== overnight done ==="
