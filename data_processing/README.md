# data_processing/ — subtask labels from the raw sim recordings (laptop)

Turns the raw recordings into `dataset/labels/subtask_boundaries.csv`: for each episode, the frame where each subtask ends, plus the wipe-face segments. **Already done (15 Dec 2026): 899 of 900 episodes are valid.** You only need this folder to re-label, for example after changing a rule.
Runs on the laptop with the repo's `.venv`. No GPU needed. Run every command from the repo root.

## Files
| File | What it does | When to run it |
|---|---|---|
| `extract_states.py` | Streams each raw archive (`Roco_ChamberTask/<batch>/*.tar.gz`, up to 19 GB each, 1.63 TB in all) from HF without saving it, and keeps only the ground-truth states, actions and gripper signals (~2 MB `.npz` per episode) in `dataset/dataset_states/<batch>/`. Resumable | First step. All batches take ~10 h |
| `label_subtasks.py` | Rule-based labels from those states: the 6 subtask end frames (open, removed, boxed, wiped, installed, closed) and the 5 wipe faces, using the official scorer's geometry. Writes `dataset/labels/subtask_boundaries.csv` | After extraction, or after changing a rule |
| `qc_contact_sheets.py` | Check by eye: for each episode, an image of head-camera frames 1 s before, at and 1 s after each boundary (`--wipe`: each wipe face). Downloads only the head-camera video. Output in `qc/` (not in git) | After labelling |
| `overnight_states.sh` | Unattended job: extract → label → upload to the HF dataset `sgeai-ecm087/ecm087-states`. Retries failed rounds | For the full extraction |
| `watchdog_overnight.sh` | Restarts `overnight_states.sh` if a download stalls for 10 min or the job dies | Alongside the overnight job |

## How to run
Quick test on a few episodes (writes to `/tmp`, so the real CSV isn't overwritten):
```bash
.venv/bin/python data_processing/extract_states.py --batches batch2 --limit 5
.venv/bin/python data_processing/label_subtasks.py --out /tmp/test_labels.csv
.venv/bin/python data_processing/qc_contact_sheets.py --labels /tmp/test_labels.csv --n 5
```
`label_subtasks.py` with no `--out` **replaces `dataset/labels/subtask_boundaries.csv`**, which training uses. Only do that for a real re-label.
Full extraction, overnight:
```bash
tmux new -s overnight
bash data_processing/overnight_states.sh                 # default batches: batch1 batch3 batch4
# Ctrl-b then d to detach; check with: tail -f dataset/dataset_states/overnight.log
nohup setsid bash data_processing/watchdog_overnight.sh >/dev/null 2>&1 &   # optional watchdog
```
Before an overnight run: an HF read token (`hf auth login`), working DNS in WSL, sleep turned off, ~2 GB for the output, and up to 20 GB of temp space per worker (the largest HDF5 is 19 GB).

To skip the extraction: the extracted `.npz` files and the CSV are also in the private HF dataset `sgeai-ecm087/ecm087-states`.

## Checking labels by eye
```bash
.venv/bin/python data_processing/qc_contact_sheets.py --n 30                       # 30 random episodes
.venv/bin/python data_processing/qc_contact_sheets.py --episodes ChamberServiceTask_<id>
.venv/bin/python data_processing/qc_contact_sheets.py --wipe --n 10                # wipe faces
```
In each row, the middle frame should show the moment named in the row title. The left frame should still be in the previous subtask, and the right frame in the next one.

## Notes
- Frame numbers in the CSV are **LeRobot frames** (`lerobot_t = hdf5_t - hdf5_offset`), so they line up with the training data.
- If you change the labels, also re-run `training/pi05_finetune/add_subtask_prompts.py` on the training pod, or a new pod picks them up on its own.
- The label rules are explained in the main README, section "Subtask labelling".
