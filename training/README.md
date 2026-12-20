# training/ — pi0.5 fine-tuning (RunPod)

Runs on a **RunPod A100 80 GB** pod. The pod has no Docker, so there is no sim here: test checkpoints on the 5060 Ti PC (`sim/`).
Run every command from the repo root.

## Files
| File | What it does | When to run it |
|---|---|---|
| `pi05_finetune/setup.sh` | One-time pod setup: Python 3.12 venv in `/workspace/venv`, torch 2.11 (CUDA 12.8), LeRobot 0.6.1, our plugin. Checks the GPU, `HF_TOKEN`, PaliGemma access, and downloads `lerobot/pi05_base` | Once per new pod (~7 min). Safe to re-run |
| `pi05_finetune/train_pi05.sh` | **The one command.** Data prep (first time only) → subtask prompts → base folder → 200-step smoke test → full run. Uploads every checkpoint to HF. Re-running resumes | After `setup.sh`, inside tmux |
| `pi05_finetune/prepare_pi05_dataset.py` | Downloads the LeRobot batches 1–4 (~86 GB), drops frozen episodes, merges them into one dataset (one video per episode), cuts the state from 77 to 16 dims, removes quaternion sign flips from the actions, recomputes stats, and picks the 5% holdout | Called by `train_pi05.sh` |
| `pi05_finetune/add_subtask_prompts.py` | Writes the per-frame prompt `<task> \|\| <done> \|\| <subtask>` into the merged dataset, from `dataset/labels/subtask_boundaries.csv`. Drops episodes with invalid labels from the train split | Called by `train_pi05.sh` |
| `pi05_finetune/make_pi05_subtask_base.py` | Builds `/workspace/pi05_subtask_base`: the `lerobot/pi05_base` weights plus our `pi05_subtask` config and processors, as the starting point for training | Called by `train_pi05.sh` |
| `pi05_finetune/train_subtask_lora.py` | `lerobot-train` limited to the frames of chosen subtasks (`SUBTASKS` env var), for **per-subtask LoRA adapters**. Swaps LeRobot's sampler for one that reads each frame's subtask from its prompt; everything else is `lerobot-train`'s own | Called by `train_pi05.sh` when `SUBTASK` is set |
| `ACT/01_train_act.ipynb` | ACT on all 900 episodes, on Google Colab (A100 or L4). The fallback policy | Only if pi0.5 fails |

## Launch a training run

### 1. Before you deploy the pod
- **Hugging Face:** accept the PaliGemma licence (`google/paligemma-3b-pt-224`). The model page says "You have been granted access" once you have. Get a **write** token for the `sgeai-ecm087` org.
- **RunPod → Secrets → Create Secret:** name `hf_token`, value = the token.

### 2. Deploy the pod (RunPod → Pods → Deploy)
- 1× **A100 80 GB**, **Secure Cloud**, any PyTorch/CUDA template.
- **Set overrides** (next to the template's CUDA version):
  - **Container Disk ≥ 300 GB**, Volume Disk 0, no network volume. Ignore the "Nothing mounted at /workspace" warning.
  - Environment variable: key `HF_TOKEN`, value `{{ RUNPOD_SECRET_hf_token }}`, typed exactly like that. RunPod puts the secret in.

### 3. On the pod (Connect → Open web terminal)
The repo is private, so clone over SSH with a key made on the pod:
```bash
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 -C "runpod" && cat ~/.ssh/id_ed25519.pub
# add the printed line at github.com/settings/keys (delete it again when the pod is terminated)
ssh-keyscan github.com >> ~/.ssh/known_hosts
```
Then:
```bash
tmux new -s train                      # everything inside tmux, so a dropped browser tab doesn't kill it
echo ${HF_TOKEN:0:6}                   # must print hf_xxx, not {{ RUN or nothing
cd /workspace
git clone git@github.com:jackalaka21/sgeai-2027-ecm087.git sgeai-2027-ecm087
cd sgeai-2027-ecm087 && git checkout <branch>
bash training/pi05_finetune/setup.sh
STEPS=20000 bash training/pi05_finetune/train_pi05.sh
```
To leave it running, press `Ctrl-b` then `d` and close the tab. To come back: open the web terminal and run `tmux attach -t train`.

### Options (environment variables for `train_pi05.sh`)
| Variable | Default | Meaning |
|---|---|---|
| `STEPS` | 30000 | Total steps. The LR schedule (warm-up and cosine decay) is scaled to fit, so pick it **before** starting: a 30k run stopped at 20k is worse than a 20k run |
| `BATCH` | 32 | Batch size. Use 16 if the smoke test runs out of memory |
| `SAVE_FREQ` | 5000 | Checkpoint (and HF upload) every N steps |
| `MODE` | `full` on 80 GB, `lora` below | `lora` = frozen vision encoder + LoRA, for 40 GB GPUs |
| `POLICY` | `pi05_subtask` | `pi05` = run 1 (single task prompt; needs a fresh `DATA` dir) |
| `RUN` | `pi05-run2-subtask` | Run name: log file, output folder and HF subfolder |
| `SUBTASK_W` | 0.5 | Weight of the subtask-text loss |
| `SKIP_SMOKE` | 0 | 1 = skip the 200-step smoke test |
| `INIT` | none (`lerobot/pi05_base`) | Starting weights: a trained checkpoint, local or `hf://org/repo/subfolder`. To continue training, or as the base of an adapter |
| `SUBTASK` | none | Train a LoRA adapter on **only this subtask's frames** (a name from `subtasks.SUBTASKS`; `;` for several). Needs `INIT`; defaults to `MODE=lora`, `SUBTASK_W=0` (the plain checkpoint picks subtasks at eval) and `RUN=pi05-lora-<subtask>` |
| `LR`, `WARMUP`, `DECAY_LR` | the pi05 preset (2.5e-5, 1000, 2.5e-6) | Learning-rate schedule: warm-up, then cosine from `LR` down to `DECAY_LR` at step `STEPS`. LoRA adapters usually want a higher `LR` (e.g. 1e-4) |

**Per-subtask adapter** (start with one subtask to validate before training the rest):
```bash
SUBTASK="open the lid" STEPS=5000 SAVE_FREQ=1000 LR=1e-4 WARMUP=200 \
  INIT=hf://sgeai-ecm087/ecm087-checkpoints/pi05-run2-subtask/020000/pretrained_model \
  bash training/pi05_finetune/train_pi05.sh        # -> HF: pi05-lora-open-the-lid/<step>/pretrained_model (adapter only, ~tens of MB)
```
Evaluate it with the plain checkpoint it was trained on: `sim/policy_server.py --checkpoint <INIT> --adapter "open the lid=<adapter>"` (see `sim/README.md`).
| `WORKERS` | CPUs − 2, max 12 | Data-loader processes (they decode video) |

## Timing and cost (A100 80 GB PCIe, measured 17 Dec 2026)
| Step | Time |
|---|---|
| `setup.sh` | ~7 min |
| Data prep: download 86 GB (~8 min), merge (~20 min), stats and prompts | **~36 min** in total |
| Loading pi0.5 before training starts | ~8 min, also on every restart |
| Smoke test (200 steps) | ~20 min |
| Training | **5.65 s/step** at batch 32: 20k steps ≈ 31 h, 30k ≈ 47 h |

At ~$2.15/h: 20k steps ≈ $68 and 30k ≈ $101, plus about $3 for setup and data prep. Data loading is not the bottleneck (0.02 s/step waiting for data), so more CPUs won't help.

## Watching a run
```bash
tail -n 30 /workspace/outputs/pi05-run2-subtask.log      # milestone lines start with [date]
grep -a -o "step:[0-9.K]* smpl[^I]*" /workspace/outputs/pi05-run2-subtask.log | tail -3   # recent loss lines
nvidia-smi; df -h /workspace
```
- **Smoke test lines:** `smoke test step time: …` (sets the time and cost), `smoke test OK`.
- **Loss:** at batch 32 the loss falls from ~6 to ~0.2 during the ~667-step warm-up, then to ~0.08 by step 4k. A low training loss doesn't mean the policy works: judge checkpoints by their **sim score**.
- **Checkpoints:** `uploaded checkpoint <step> -> sgeai-ecm087/ecm087-checkpoints/<run>/<step>`. On HF, each checkpoint folder holds `pretrained_model/`, which is everything `sim/` needs.
- **Harmless warnings:** `FutureWarning: Support for Transformers < 5.6 is deprecated in PEFT` (printed once per data worker), `Vision embedding key might need handling`, and `Device 'mps' is not available`.

## Rules (each was learned the hard way)
- **Never press Stop on the pod.** It erases the container disk: the data (1 h to redo) and the local checkpoint with the optimizer state. When the run is done, wait for `=== <run> done` in the log, then **Terminate**.
- **Never press Ctrl-C in the training window.** In a terminal it stops the run instead of copying. To copy text: Shift + drag, then Ctrl+Shift+C. To look around, open another tmux window (`Ctrl-b c`).
- **Don't `git pull` while `train_pi05.sh` is running.** Bash reads the script as it runs, so a change mid-run can break it.
- **Resuming:** re-run `train_pi05.sh` with the same `STEPS` on the same pod, and it continues exactly from `checkpoints/last`. HF has only the weights, not the optimizer state, so a new pod can only *warm-start* from an HF checkpoint (fresh optimizer and LR schedule), not resume exactly.
- **Restarting before the first checkpoint** with different settings: if `/workspace/outputs/<run>/` exists, delete it first, or LeRobot refuses to start.
