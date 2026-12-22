#!/usr/bin/env bash
# pi0.5 fine-tuning on RunPod: data prep (if needed) -> 200-step smoke test -> full run.
# Checkpoints are uploaded to HF as they appear; once uploaded, all but the newest are deleted locally.
# Re-running resumes: data prep is skipped if done, and the full run continues from the last checkpoint.
#
#   tmux new -s train
#   bash training/pi05_finetune/train_pi05.sh                       # run 2 (default): pi05_subtask, predicts its own subtask
#   POLICY=pi05 RUN=pi05-run1 bash training/pi05_finetune/train_pi05.sh   # run 1: single task prompt (needs a fresh DATA dir)
#   RUN=pi05-run2-b16 BATCH=16 bash training/pi05_finetune/train_pi05.sh
#   MODE=lora bash training/pi05_finetune/train_pi05.sh             # force LoRA (auto on <80 GB GPUs)
#   SKIP_SMOKE=1 bash training/pi05_finetune/train_pi05.sh          # skip the smoke test
#
# Per-subtask LoRA adapter on top of a trained checkpoint (only that subtask's frames; see train_subtask_lora.py):
#   SUBTASK="open the lid" STEPS=5000 SAVE_FREQ=1000 LR=1e-4 WARMUP=200 \
#     INIT=hf://sgeai-ecm087/ecm087-checkpoints/pi05-run2-subtask/020000/pretrained_model \
#     bash training/pi05_finetune/train_pi05.sh                     # -> run pi05-lora-open-the-lid
# Continue full training from a checkpoint with a fresh schedule:
#   INIT=hf://.../020000/pretrained_model RUN=pi05-run2-cont STEPS=20000 LR=1e-5 WARMUP=500 \
#     bash training/pi05_finetune/train_pi05.sh
# INIT: starting weights (local folder or hf://org/repo/subfolder); default: pi05_base for a new run.
# LR / WARMUP / DECAY_LR: learning-rate schedule overrides (cosine from LR down to DECAY_LR over STEPS).
set -uo pipefail

cd "$(dirname "$0")/../.." || exit 1
WS=${WS:-/workspace}
PY=$WS/venv/bin/python
TRAIN=$WS/venv/bin/lerobot-train
export HF_HOME=$WS/hf_cache HF_XET_HIGH_PERFORMANCE=1 TOKENIZERS_PARALLELISM=false   # fast HF downloads (hf_transfer is retired)

POLICY=${POLICY:-pi05_subtask}
SUBTASK=${SUBTASK:-}          # per-subtask adapter: train only on this subtask's frames ('a;b' for several)
INIT=${INIT:-}
if [ -n "$SUBTASK" ]; then
  [ "$POLICY" = pi05_subtask ] || { echo "SUBTASK needs POLICY=pi05_subtask (per-frame subtask prompts)"; exit 1; }
  [ -n "$INIT" ] || { echo "SUBTASK: set INIT=<trained checkpoint> (adapters go on top of it, e.g. .../020000/pretrained_model)"; exit 1; }
  RUN=${RUN:-pi05-lora-$(echo "$SUBTASK" | sed 's/+/plus/g; s/-/minus/g' | tr 'A-Z;' 'a-z_' | tr -c 'a-z0-9_\n' '-')}
  # the plain checkpoint picks the subtask at eval; the adapter only has to act
  SUBTASK_W=${SUBTASK_W:-0}
  MODE=${MODE:-lora}          # an adapter, not a full copy of the model (MODE=full to override)
fi
RUN=${RUN:-$([ "$POLICY" = pi05_subtask ] && echo pi05-run2-subtask || echo pi05-run1)}
SUBTASK_W=${SUBTASK_W:-0.5}   # weight of the subtask-text loss (pi05_subtask only)
DATA=${DATA:-$WS/ecm087_pi05}
RAW=${RAW:-$WS/raw}
OUT=$WS/outputs/$RUN
STEPS=${STEPS:-30000}
BATCH=${BATCH:-32}
SAVE_FREQ=${SAVE_FREQ:-5000}
# CPUs this pod may use (its cgroup quota; nproc shows the whole host). batch2 videos have a keyframe only
# every 250 frames, so reading one frame costs ~0.5 s of CPU: give the data loader most of the CPUs.
CPUS=$(awk '$1 != "max" {printf "%d", $1 / $2}' /sys/fs/cgroup/cpu.max 2>/dev/null)
[ -n "$CPUS" ] || CPUS=$(awk '$1 > 0 {printf "%d", $1 / 100000}' /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null)
[ -n "$CPUS" ] || CPUS=$(nproc)
WORKERS=${WORKERS:-$(( CPUS - 2 > 12 ? 12 : (CPUS - 2 < 4 ? 4 : CPUS - 2) ))}
HF_CKPT_REPO=${HF_CKPT_REPO:-sgeai-ecm087/ecm087-checkpoints}
MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
MODE=${MODE:-$([ "$MEM_MB" -ge 70000 ] && echo full || echo lora)}
LOG=$WS/outputs/$RUN.log
mkdir -p "$WS/outputs"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

log "=== $RUN: policy=$POLICY mode=$MODE steps=$STEPS batch=$BATCH gpu_mem=${MEM_MB}MB cpus=$CPUS workers=$WORKERS ==="

# ---------------------------------------------------------------- 1. data
if [ ! -f "$DATA/meta/ecm087_split.json" ]; then
  log "preparing dataset -> $DATA (download ~90 GB + merge; ~1-2 h)"
  $PY training/pi05_finetune/prepare_pi05_dataset.py --raw "$RAW" --out "$DATA" 2>&1 \
      | grep --line-buffered -v -E "moov atom|annexb" | tee -a "$LOG"
  [ -f "$DATA/meta/ecm087_split.json" ] || { log "data prep FAILED"; exit 1; }
  [ "${KEEP_RAW:-0}" = 1 ] || { log "deleting raw episode folders ($RAW)"; rm -rf "$RAW"; }
fi
if [ "$POLICY" = pi05_subtask ]; then
  if [ ! -f "$DATA/meta/ecm087_subtasks.json" ]; then
    log "writing per-frame subtask prompts (dataset/labels/subtask_boundaries.csv)"
    $PY training/pi05_finetune/add_subtask_prompts.py --root "$DATA" --labels dataset/labels/subtask_boundaries.csv 2>&1 | tee -a "$LOG"
    [ -f "$DATA/meta/ecm087_subtasks.json" ] || { log "subtask prompts FAILED"; exit 1; }
  fi
  if [ -n "$INIT" ]; then
    # starting weights from a trained checkpoint (local folder, or hf://org/repo/subfolder -> downloaded)
    BASE=$($PY - "$INIT" <<'PYEOF' 2>>"$LOG"
import sys
from pathlib import Path
p = sys.argv[1]
if p.startswith("hf://"):
    from huggingface_hub import snapshot_download
    org, repo, sub = p[5:].split("/", 2)
    p = str(Path(snapshot_download(f"{org}/{repo}", allow_patterns=[f"{sub}/*"])) / sub)
d = Path(p)
if not (d / "model.safetensors").exists():
    sys.exit(f"INIT {d}: no model.safetensors (a LoRA adapter can't be a starting point; merge it first)")
print(d)
PYEOF
) || { log "INIT $INIT: download/check FAILED"; exit 1; }
    log "starting weights: $INIT -> $BASE"
    # lerobot-train normalises with this dataset's stats. They must equal the ones INIT was trained with:
    # an adapter is applied on top of INIT and normalised with INIT's processors at eval (the server refuses a mismatch).
    if ! $PY - "$BASE" "$DATA/meta/stats.json" <<'PYEOF' 2>&1 | tee -a "$LOG"
import json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file
base, stats = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
files = sorted(base.glob("policy_preprocessor_step_*_normalizer_processor.safetensors"))
if not files:
    sys.exit(f"stats check: no normalizer stats in {base}")
bad, n = [], 0
for key, a in load_file(str(files[0])).items():
    feat, stat = key.rsplit(".", 1)
    # image stats are sampled per run and unused (VISUAL normalisation is IDENTITY): only state/action matter
    if feat.startswith("observation.images.") or feat not in stats or stat not in stats[feat]:
        continue
    n += 1
    if not np.allclose(a, np.asarray(stats[feat][stat], dtype=a.dtype).reshape(a.shape), atol=1e-5):
        bad.append(key)
if n == 0:
    sys.exit("stats check: nothing to compare")
if bad:
    sys.exit(f"stats check FAILED: this dataset's stats differ from INIT's ({bad[:6]}). The dataset changed since INIT "
             "was trained; an adapter trained here would be refused at eval.")
print(f"stats check OK: {n} stats match INIT's")
PYEOF
    then
      log "INIT stats check FAILED (see above); not training"; exit 1
    fi
  else
    BASE=$WS/pi05_subtask_base
    [ -f "$BASE/policy_preprocessor.json" ] || $PY training/pi05_finetune/make_pi05_subtask_base.py --out "$BASE" 2>&1 | tee -a "$LOG"
    [ -f "$BASE/policy_preprocessor.json" ] || { log "pi05_subtask base folder FAILED"; exit 1; }
  fi
  POLICY_ARGS=(--policy.type=pi05_subtask --policy.pretrained_path="$BASE" --policy.subtask_loss_weight="$SUBTASK_W")
else
  [ -f "$DATA/meta/ecm087_subtasks.json" ] && { log "DATA has subtask prompts; run 1 needs a fresh DATA dir (DATA=...)"; exit 1; }
  POLICY_ARGS=(--policy.type=pi05 --policy.pretrained_path="${INIT:-lerobot/pi05_base}")
fi
[ -n "${LR:-}" ] && POLICY_ARGS+=(--policy.optimizer_lr="$LR")
[ -n "${WARMUP:-}" ] && POLICY_ARGS+=(--policy.scheduler_warmup_steps="$WARMUP")
[ -n "${DECAY_LR:-}" ] && POLICY_ARGS+=(--policy.scheduler_decay_lr="$DECAY_LR")
POLICY_ARGS+=(--policy.scheduler_decay_steps="$STEPS")   # finish the cosine decay at the last step
if [ -n "$SUBTASK" ]; then
  export SUBTASKS="$SUBTASK" DATASET_ROOT="$DATA"
  TRAIN="$PY training/pi05_finetune/train_subtask_lora.py"   # lerobot-train limited to SUBTASK's frames
  log "subtask adapter: $SUBTASK (subtask loss weight $SUBTASK_W)"
fi
TRAIN_EPS=$(jq -c .train "$DATA/meta/ecm087_split.json")
log "train episodes: $(jq '.train|length' "$DATA/meta/ecm087_split.json"), holdout: $(jq '.holdout|length' "$DATA/meta/ecm087_split.json")"

# ---------------------------------------------------------------- common args
ARGS=(
  --dataset.repo_id=local/ecm087_pi05 --dataset.root="$DATA" --dataset.episodes="$TRAIN_EPS"
  --tolerance_s=0.001
  "${POLICY_ARGS[@]}"
  --policy.dtype=bfloat16 --policy.gradient_checkpointing=true
  --policy.push_to_hub=false --policy.device=cuda
  --num_workers="$WORKERS" --log_freq=100 --wandb.enable="${WANDB:-false}"
)
if [ "$MODE" = lora ]; then
  # 40 GB fallback: frozen vision encoder + LoRA. Targets: the action expert (pi05 default),
  # plus the VLM attention layers for pi05_subtask (it has to learn to write subtasks)
  ARGS+=(--policy.freeze_vision_encoder=true --peft.method_type=LORA --peft.r=32)
fi

# ---------------------------------------------------------------- 2. smoke test
if [ "${SKIP_SMOKE:-0}" != 1 ] && [ ! -f "$OUT.smoke_ok" ]; then
  log "smoke test: 200 steps"
  rm -rf "$OUT-smoke" "$OUT-smoke.log"
  if $TRAIN "${ARGS[@]}" --batch_size="$BATCH" --steps=200 --save_freq=200 --log_freq=20 \
       --output_dir="$OUT-smoke" --job_name="$RUN-smoke" 2>&1 | tee -a "$LOG" "$OUT-smoke.log"; then
    nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee -a "$LOG"
    # LeRobot's pi0.5 loader only PRINTS a warning if the pretrained weights fail to load, then trains
    # from random weights. Stop here instead of wasting the run.
    if ! grep -q "All keys loaded successfully" "$OUT-smoke.log"; then
      log "smoke test FAILED: the pi0.5 pretrained weights did NOT load (see 'Missing keys' / 'Could not load' above)"; exit 1
    fi
    if grep -q -E "loss:(nan|inf)" "$OUT-smoke.log"; then
      log "smoke test FAILED: the loss became NaN/inf"; exit 1
    fi
    # mean step time from LeRobot's log lines, skipping the first (start-up)
    read -r UPDT_S DATA_S < <(grep -o -E "updt_s:[0-9.]+ data_s:[0-9.]+" "$OUT-smoke.log" | tail -n +2 |
        awk -F'[: ]' '{u += $2; d += $4; n++} END {if (n) printf "%.2f %.2f\n", u / n, d / n; else print "0 0"}')
    log "smoke test step time: ${UPDT_S}s training + ${DATA_S}s waiting for data -> about" \
        "$(awk -v u="$UPDT_S" -v d="$DATA_S" -v n="$STEPS" 'BEGIN {printf "%.0f", n * (u + d) / 3600}') h for $STEPS steps"
    if awk -v u="$UPDT_S" -v d="$DATA_S" 'BEGIN {exit !(d > 0.25 * u)}'; then
      log "WARNING: the GPU waits for data ${DATA_S}s per step. Fix before the full run: WORKERS=<more than $WORKERS> if the pod has spare CPUs"
    fi
    touch "$OUT.smoke_ok"; rm -rf "$OUT-smoke"
    log "smoke test OK: weights loaded, loss finite (check that it went down above)"
  else
    log "smoke test FAILED: see $LOG (OOM -> BATCH=16 or MODE=lora)"; exit 1
  fi
fi

# ---------------------------------------------------------------- 3. checkpoint uploader (background)
uploader() {
  while true; do
    for ck in "$OUT"/checkpoints/[0-9]*; do
      [ -d "$ck/pretrained_model" ] || continue
      step=$(basename "$ck"); marker="$ck/.uploaded"
      [ -f "$marker" ] && continue
      # LeRobot repoints checkpoints/last only after a save has fully finished
      last=$(basename "$(readlink -f "$OUT/checkpoints/last" 2>/dev/null)" 2>/dev/null)
      [[ "$last" =~ ^[0-9]+$ && "$step" =~ ^[0-9]+$ ]] && [ "$((10#$last))" -ge "$((10#$step))" ] || continue
      if $PY -c "
from huggingface_hub import HfApi, create_repo
create_repo('$HF_CKPT_REPO', private=True, exist_ok=True)
HfApi().upload_folder(repo_id='$HF_CKPT_REPO', folder_path='$ck/pretrained_model',
    path_in_repo='$RUN/$step/pretrained_model', commit_message='$RUN step $step')
"; then
        touch "$marker"; log "uploaded checkpoint $step -> $HF_CKPT_REPO/$RUN/$step"
        # keep only the checkpoint 'last' points to (needed to resume); older ones are safe on HF
        keep=$(readlink -f "$OUT/checkpoints/last")
        for old in "$OUT"/checkpoints/[0-9]*; do
          [ "$(readlink -f "$old")" != "$keep" ] && [ -f "$old/.uploaded" ] && rm -rf "$old"
        done
        log "disk: $(df -h "$WS" | awk 'NR==2{print $3" used, "$4" free"}')"
      else
        log "upload of $step failed, will retry"
      fi
    done
    sleep 120
  done
}
uploader & UPLOADER_PID=$!
trap 'kill $UPLOADER_PID 2>/dev/null' EXIT

# ---------------------------------------------------------------- 4. full run (resumes)
if [ -f "$OUT/checkpoints/last/pretrained_model/train_config.json" ]; then
  log "resuming $RUN from $(readlink -f "$OUT/checkpoints/last")"
  $TRAIN --config_path="$OUT/checkpoints/last/pretrained_model/train_config.json" --resume=true 2>&1 | tee -a "$LOG"
else
  log "full run: $STEPS steps, save every $SAVE_FREQ"
  $TRAIN "${ARGS[@]}" --batch_size="$BATCH" --steps="$STEPS" --save_freq="$SAVE_FREQ" \
      --output_dir="$OUT" --job_name="$RUN" 2>&1 | tee -a "$LOG"
fi
log "training exited; waiting for checkpoint uploads (max 2 h)"
for _ in $(seq 1 120); do
  pending=0
  for ck in "$OUT"/checkpoints/[0-9]*; do [ -f "$ck/.uploaded" ] || pending=$((pending + 1)); done
  [ "$pending" -eq 0 ] && break
  sleep 60
done
[ "${pending:-0}" -eq 0 ] || log "WARNING: $pending checkpoint(s) not uploaded; re-run this script to retry"
log "=== $RUN done. Checkpoints: https://huggingface.co/$HF_CKPT_REPO/tree/main/$RUN ==="
