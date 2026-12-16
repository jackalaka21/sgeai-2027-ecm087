#!/usr/bin/env bash
# Watchdog for overnight_states.sh. Every 30 s:
#  - if any in-progress download (dataset/dataset_states/_tmp/<episode>/) has not grown for STALL_S seconds,
#    kill the extractor; overnight_states.sh then starts a new round (finished episodes are skipped).
#    The watchdog also cuts the 5-minute pause between rounds short.
#  - if overnight_states.sh is no longer running but extraction is incomplete, relaunch it.
#  Stops once all EXPECTED episodes are extracted and overnight logs "overnight done".
#   nohup setsid bash data_processing/watchdog_overnight.sh >/dev/null 2>&1 &
#   tail -f dataset/dataset_states/watchdog.log
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=dataset/dataset_states
WLOG=$OUT/watchdog.log
STALL_S=${STALL_S:-600}
EXPECTED=${EXPECTED:-673}           # batch1 173 + batch3 200 + batch4 300
log() { echo "[$(date '+%F %T')] $*" >> "$WLOG"; }
count_done() { ls $OUT/batch1/*.npz $OUT/batch3/*.npz $OUT/batch4/*.npz 2>/dev/null | grep -vc '\.part\.npz'; }
overnight_pid() { pgrep -f "bash data_processing/overnight_states.sh" | head -1; }
extract_pid() { pgrep -f "data_processing/extract_states.py" | head -1; }

log "watchdog start (stall limit ${STALL_S}s)"
while true; do
  now=$(date +%s); done_n=$(count_done)
  opid=$(overnight_pid)
  if [ -z "$opid" ]; then
    if [ "$done_n" -ge "$EXPECTED" ] && grep -q "overnight done" $OUT/overnight.log; then
      log "all $done_n episodes done and overnight finished; watchdog exiting"; exit 0
    fi
    if [ "$done_n" -lt "$EXPECTED" ]; then
      log "overnight not running and only $done_n/$EXPECTED done -> relaunching"
      nohup setsid bash data_processing/overnight_states.sh >/dev/null 2>&1 &
      sleep 60; continue
    fi
  fi
  # stalled downloads: newest mtime inside each temp dir
  stalled=""
  for d in $OUT/_tmp/*/; do
    [ -d "$d" ] || continue
    newest=$(find "$d" -printf '%T@\n' 2>/dev/null | sort -n | tail -1); newest=${newest%.*}
    [ -n "$newest" ] || continue
    age=$((now - newest))
    if [ "$age" -gt "$STALL_S" ]; then
      # not stalled if this episode is in the npz-writing phase
      ep=$(basename "$d" | grep -oE 'ChamberServiceTask_[0-9]+')
      recent_part=$(find $OUT/batch*/ -name "${ep}*.part.npz" -newermt "$(date -d @$((now - STALL_S)) +%FT%T)" 2>/dev/null | head -1)
      [ -z "$recent_part" ] && stalled="$stalled $(basename "$d")(${age}s)"
    fi
  done
  epid=$(extract_pid)
  if [ -n "$stalled" ] && [ -n "$epid" ]; then
    log "STALLED:$stalled -> killing extractor pid $epid ($done_n/$EXPECTED done)"
    kill "$epid"; sleep 10; kill -9 "$epid" 2>/dev/null
    # skip the 5-min pause in overnight_states.sh
    for _ in $(seq 1 30); do
      opid=$(overnight_pid); sp=$([ -n "$opid" ] && pgrep -P "$opid" -x sleep)
      if [ -n "$sp" ]; then kill $sp; log "skipped round pause; next round starting"; break; fi
      sleep 2
    done
  fi
  sleep 30
done
