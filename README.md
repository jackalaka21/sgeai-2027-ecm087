# RoboSG! 2027 — Chamber Service pi0.5 (Team ECM-087)

Team ECM-087's entry in the **Singapore Embodied AI Challenge for Manufacturing (RoboSG! 2027)**. We fine-tune **pi0.5** (LeRobot `pi05`) on the provided simulation demonstrations and submit it to the online simulation leaderboard. This file is also the context file for Claude Code.

## Deadlines
| Date | Milestone |
|---|---|
| 16 Dec 2026 | Submission path confirmed; official ACT baseline submitted as a safety net; sim running on the 5060 Ti |
| 15 Dec 2026 | ✅ Subtask labels for all 900 episodes (899 valid); `pi05_subtask` policy written and smoke-tested |
| 16 Dec 2026 | pi0.5 run 2 (`pi05_subtask`) training on RunPod (run 1 skipped) |
| 19–20 Dec 2026 | First pi0.5 score in the sim |
| 28 Dec 2026 | Feature freeze: pick the best checkpoint by sim score |
| 29–30 Dec 2026 | Submit (buffer before the deadline) |
| **31 Dec 2026** | Online simulation phase closes |
| 20 Mar 2027 | Onsite finals, Singapore |

## What's in this repo
One folder per machine, named after the job done there. Run every command from the repo root.

```
data_processing/   Laptop   raw sim recordings -> subtask labels (done 15 Dec)
training/          RunPod   pi05_finetune/ (dataset prep + pi0.5 training), ACT/ (fallback)
sim/               5060 Ti  sim, policy server, submission image
lerobot_plugin/    shared   our pi05_subtask model code (used by training/ and sim/)
dataset/           shared   labels/ (the label CSV, in git) and dataset_states/ (extracted states, local only)
docs/                       reading list
```

| Machine | Hardware | Notes |
|---|---|---|
| **Laptop** → `data_processing/` | WSL, 15 GB RAM, RTX 4060 8 GB | Labelling and writing code. Too small to load pi0.5: never run training or model tests here |
| **RunPod** → `training/` | A100 80 GB (Secure Cloud) + 300 GB container disk | No Docker, so no sim |
| **5060 Ti PC** → `sim/` | RTX 5060 Ti 16 GB | Runs the organisers' sim image as provided, our policy server, and builds the submission image |

### `data_processing/` (laptop): labels, only needed to re-label
| File | What it does |
|---|---|
| `extract_states.py` | Streams each raw `.tar.gz` from Hugging Face, keeps only the ground-truth states, actions and gripper signals (~2 MB `.npz` per episode) in `dataset/dataset_states/`, and throws the rest away. Resumable |
| `label_subtasks.py` | Rule-based labels from those states: the frame where each subtask ends, plus the wipe-face segments using the scorer's geometry. Writes `dataset/labels/subtask_boundaries.csv` |
| `qc_contact_sheets.py` | Makes an image per episode with head-camera frames around each label boundary, to check the labels by eye. Output goes to `qc/` (not in git) |
| `overnight_states.sh` | Unattended run: extract → label → upload to the HF dataset `sgeai-ecm087/ecm087-states`, retrying failed rounds |
| `watchdog_overnight.sh` | Restarts `overnight_states.sh` if a download stalls or the job dies |

### `training/` (RunPod)
| File | What it does |
|---|---|
| **`pi05_finetune/`** | **Our main run** |
| `pi05_finetune/setup.sh` | One-time pod setup: Python env on the volume, LeRobot 0.6.1, our plugin, and checks for the GPU, `HF_TOKEN` and PaliGemma access |
| `pi05_finetune/train_pi05.sh` | **The one command to run.** Data prep (first time only) → subtask prompts → base folder → 200-step smoke test → 30k-step run. Uploads each 5k checkpoint to HF and resumes if re-run |
| `pi05_finetune/prepare_pi05_dataset.py` | Downloads the LeRobot batches 1–4 (~92 GB), drops frozen episodes, merges them, cuts the state to 16 dims, fixes quaternion sign flips, recomputes stats and picks the 5% holdout |
| `pi05_finetune/add_subtask_prompts.py` | Writes the per-frame prompt `<task> \|\| <done> \|\| <subtask>` into the merged dataset from `dataset/labels/subtask_boundaries.csv` |
| `pi05_finetune/make_pi05_subtask_base.py` | Builds the starting folder for training: `lerobot/pi05_base` weights plus our processors |
| `ACT/01_train_act.ipynb` | ACT on Colab: the fallback policy |

### `sim/` (5060 Ti PC)
| File | What it does |
|---|---|
| `setup_sim.sh` | **Run once.** Downloads the organisers' sim image from Hugging Face (16 GB), checks its checksum, loads it into Docker (~53 GB) and checks the GPU works inside it |
| `run_sim.sh` | **Starts the organisers' sim, unchanged**, with the flags from their deployment doc. It waits for a policy on `127.0.0.1:50000` and writes the score to `sim/eval_result/chamber_service_metrics.json` when the policy disconnects |
| `check_sim.sh` / `check_sim.py` | Connection test (no model): connects, resets once, prints every observation key and shape, and saves the camera images. `check_sim.sh` runs it inside the sim container |
| `setup_policy_env.sh` | **Run once.** Python env for the policy server in `~/ecm087-venv`: PyTorch for CUDA 12.8 (the 5060 Ti needs it), LeRobot 0.6.1 and our plugin, plus a GPU test |
| `policy_server.py` | **Our policy, driving the sim.** Loads a checkpoint (local folder or `hf://…`) with its saved pre/post-processors, feeds the 3 cameras + the state subset the model was trained on (16 of 77 for pi0.5), sends 20-dim actions, and for `pi05_subtask` keeps the Done memory (a subtask switch needs 3 of the last 5 re-plans; fixed-order earlier steps are filled in). Logs each re-plan (subtask, Done, inference ms, GPU memory) to `sim/eval_result/<run>/epNN.csv`. Supports `pi05_subtask`, `pi05`, `act` |
| `deploy.yaml` | Server settings: policy type, checkpoint, task text, actions per re-plan, hysteresis, which sim observation key feeds each model input (`obs_keys`), IPC address |
| `Dockerfile`, `requirements.txt` | The offline submission image (build with `docker build -f sim/Dockerfile .` from the repo root). The GitHub runner (`.github/workflows/build-docker.yml`) is too small for pi0.5, so build it on this PC |

**Running the sim (5060 Ti PC):**
```bash
bash sim/setup_sim.sh      # once
bash sim/run_sim.sh        # terminal 1: the sim (needs a display); wait until it's waiting for a policy
bash sim/check_sim.sh      # terminal 2: connection test
bash sim/setup_policy_env.sh && source ~/ecm087-venv/bin/activate     # once
python sim/policy_server.py --policy-type act --n-action-steps 1 \
    --checkpoint hf://sgeaichallenge/ecm27_sim_track/checkpoint-50000/pretrained_model   # terminal 2: official baseline ACT
```
The sim image predates the leaderboard's 13-point scorer by one commit: its wipe score counts any 5 wipe contacts, while the leaderboard needs 5 different faces. Check wipes in the video rather than trusting that number.

### Shared
| Path | What it is |
|---|---|
| `lerobot_plugin/lerobot_policy_pi05_subtask/` | **Our policy** (a LeRobot plugin). `subtasks.py`: the 11 subtasks, per-frame labels and the Done rule. `processor_pi05_subtask.py`: builds the prompt and adds the training-only Done noise. `modeling_pi05_subtask.py`: the subtask loss and picking the subtask at eval. `configuration_pi05_subtask.py`: settings |
| `dataset/labels/subtask_boundaries.csv` | One row per episode: subtask end frames, wipe segments and credits, validity flags |
| `docs/RESEARCH_LONG_HORIZON.md` | Reading list on long-horizon policies and what we took from it |
| `dataset/dataset_states/`, `.venv/` | Local only, ignored by git |

## Task
Chamber preventive maintenance, 6 subtasks in order:
1. Open the chamber lid
2. Remove the old disk
3. Place it in the storage box
4. Wipe the chamber (floor, X−, X+, Y−, Y+)
5. Install the replacement disk
6. Close the lid

The leaderboard is scored out of 260 points (20 episodes × 13), with per-subtask results. **Official scoring** (sim repo `robofinals_tasks/chamber_service_task.py`): open 2 (lid lifted 1 cm; open and still for 1 s), extract 1, pack in box 1, **wipe 6 (sponge lifted + 5 faces × 1, any order)**, replace 2 (lifted; placed within 5 cm and still), close 1. Stages are gated: a stage is only scored after every point of the previous stage. **Missing one wipe face therefore loses up to 9 of 13 points.** The organisers say final task definitions may change for the **finals**. A forward-only subtask switcher is fine for the online phase, but don't hard-code object layouts.

## Robot
Galbot mobile bimanual robot (`robot_type: Galbot-Mobile`), 30 fps.
- **Action (20-dim float32):** `[0:7]` left end-effector pose (xyz + unit quaternion), `[7:14]` right end-effector pose, `[14]` left gripper (±1), `[15]` right gripper (±1), `[16:20]` wheels.
  - The official docs call `[0:14]` "arm 7 + arm 7". The data shows end-effector poses: the quaternion norm is 1.000 in every frame. The replay test must confirm this.
  - The right gripper does nearly all the grasping; the left is rarely used.
  - The evaluator also accepts 19-dim body-velocity actions. We use the 20-dim wheel format, which is what the data uses.
- **State (77-dim):** all robot joint positions. **Chosen subset (16 dims) for pi05:** left arm `[50,53,55,57,59,61,63]`, right arm `[51,54,56,58,60,62,64]`, left gripper `65`, right gripper `69` (indices from the HDF5 action config). The other dims are 39 wrapping omni-wheel rollers (6–27, 29–45), wheel angles (1–4), mirrored finger joints (66–68, 70–76), near-constant torso and head joints, and dim 28 (unidentified, a wheel-like accumulating angle). Many dims wrap at ±2π (wheels or continuous joints). The HDF5 `env_args` confirms that the actions are absolute `arm_link7` poses in `base_link` with **wxyz** quaternions (DLS IK), binary grippers (closed = 1.703 rad), and wheel **joint velocities**. pi0.5 takes at most 32 state dims, so we use a **subset**: arm, gripper, torso and head joints, with wrapping wheel angles dropped. The chosen indices will be recorded here once fixed.
- **Cameras:** `first_person_camera_rgb` (head, 480×640) and `left_hand_camera_rgb` / `right_hand_camera_rgb` (wrists, 224×224). pi05 resizes to 224 itself, with padding.

## Dataset
Hugging Face: `sgeaichallenge/ecm2027_sim_data`

| Source | Contents | Use |
|---|---|---|
| `Roco_ChamberTask_LeRobot_v30/batch1..4` (173 / 227 / 200 / 300 episodes, ~92 GB) | LeRobot v3.0: state, action, 3 h264 videos. One single-episode dataset per folder | **Training data.** All 4 batches are usable; the batch2 copy here is not frozen (verified) |
| `Roco_ChamberTask/batch1..4/*.tar.gz` (~1.6 TB) | Raw `galbot_success.hdf5`, including `states/` (lid joints, disk and sponge poses) | **Labelling only**: we extract `states/` and discard the rest |
| `docker/chamber_service/1fd0e3ea9/` | Evaluation sim image | Local eval |

- Episode length varies from about 4.2k to 7.6k frames (140–250 s).
- Per episode, the LeRobot state and action file is about 2.5–4 MB. Videos are about 27–48 MB (batch1/3/4) and about 400 MB (batch2). **Videos are only downloaded on the RunPod training pod (~92 GB; batch2 alone is 68 GB), never locally.**
- Raw HDF5 frame *t* equals LeRobot frame *t* (verified; the HDF5 has one extra trailing frame).
- Don't use the `galbot.zip` inside batch2 archives (frozen state). Ignore the HF dataset viewer.
- The Drive folder `sgeai-2027-ecm087/data` holds only 4 sample episodes; don't use it as a data source.
- Each episode is the whole 6-subtask task with one task label. Subtask boundaries come from our own labelling (below).

## Subtask labelling
Rule-based, using the simulator's **ground-truth object states** from the raw HDF5. No deep learning and no manual frame-by-frame labelling.
- `data_processing/extract_states.py` streams each archive from Hugging Face (the archive is never saved), copies only the HDF5 to a temp file, keeps `states/` (chamber joints, object poses) plus actions, end-effector and gripper signals (~2 MB per episode, `.npz`), and deletes the temp file. It can resume, and logs to `dataset/dataset_states/manifest.jsonl`. Tested on batch1–4 (14 Dec): the same object names in every batch (`Chamber001_01` lid, `Chamber002` / `Chamber002_01` disks, `spongebody`, `Table291`).
- Raw sizes: batch1 490 GB, batch2 17 GB, batch3 517 GB, batch4 606 GB (**1.63 TB**). The batch1/3/4 archives are almost entirely the HDF5 itself, so the whole archive has to be streamed. Measured ~35–45 MB/s with 3–4 parallel streams, so **~10 h** for everything.
- `data_processing/label_subtasks.py` applies these rules. Objects are identified by role, e.g. the old disk is the one that starts in the chamber.
  1. Open lid: start → lid joint about 90% open
  2. Remove old disk: → old disk lifted out of the chamber
  3. Place in box: → old disk comes to rest in the box
  4. Wipe → sponge put down for the last time. Inside it, the **5 wipe faces** (floor, X−, X+, Y−, Y+) use the **official scorer's geometry** (`robofinals_tasks/chamber_service_task.py`): the nearest cavity face to the sponge centre, relative to the old disk's resting pose (cavity ±0.344 / ±0.347 m, floor 0.183 m below). A face counts as credited after 0.5 s of contact. The CSV gives `wipe_credits` (frame per face) and `wipe_credit_order`. 224/227 demos credit all 5 faces. The order varies (38 orders; most start with the floor or X+). Checked by eye on 41 wipe sheets.
  5. Install: → new disk comes to rest in the chamber
  6. Close lid: → lid closed
- Output: `dataset/labels/subtask_boundaries.csv` (committed; also in the private HF dataset `sgeai-ecm087/ecm087-states` with the extracted `.npz` files). Episodes with missing or out-of-order events are flagged and excluded from run 2.
- **Frame indices are LeRobot v3.0 frames.** The LeRobot conversion drops the first raw frames (and the last one): `lerobot_t = hdf5_t - hdf5_offset`. batch2 has `hdf_start_frame` in each episode's `conversion_report.json` (9 in 89 of 227 episodes, else 0). batch1/3/4 have no report, so the offset is found by matching the LeRobot `action` column against the HDF5 actions, which match exactly: 8 for all 673 episodes. Labels: 899/900 valid (batch4 …385732 is `out_of_order`: the sponge was put down after the new disk was installed).
- "Install" ends when the new disk is seated, the gripper has released and the hand has moved more than 5 cm away. "Disk at rest" alone was too early, because the gripper is often still holding or re-grasping it.
- Status (14 Dec): batch2 is 227/227 valid. Median durations: open 14 s, remove 11 s, box 5 s, **wipe 105 s**, install 25 s, close 10 s. Checked by eye on head-camera contact sheets (`data_processing/qc_contact_sheets.py`, ~30 episodes).

## Approach
- **Policy:** LeRobot `pi05` from `lerobot/pi05_base`. **Full fine-tune** on 1× A100 80 GB, in bf16 with gradient checkpointing, batch 32, 20–30k steps, saving every 5k. If only an A100 40 GB is available, freeze the vision encoder and use LoRA.
- **Run 2 (current plan; run 1 skipped):** `pi05_subtask` (`lerobot_plugin/lerobot_policy_pi05_subtask`, a LeRobot plugin). It works like the pi0.5 paper's high-level inference: the model writes its current subtask, then acts on it. Background reading: `docs/RESEARCH_LONG_HORIZON.md`.
  - **11 subtasks:** open lid, take out the old part, pack it, pick up the sponge, wipe the floor or wall X-/X+/Y-/Y+, install the new part, close lid. The per-frame labels come from `dataset/labels/subtask_boundaries.csv`, and the wipe faces come from the scorer-geometry segments.
  - **Prompt:** `Task: <task>. Done: <completed subtasks>, State: <bins>;\nSubtask: <subtask>;\nAction: `. **Done** is the memory: the current frame can't show which walls are already wiped. A subtask is added to Done when the subtask changes, and the same rule is used for the labels and for the policy server at eval.
  - **Done noise (training only):** in 12% of samples (`done_noise_p`) one Done item is dropped or a not-done subtask is added, with the true subtask kept as the target. This counters *exposure bias*: at eval, Done is built from the model's own predictions and can be wrong.
  - **Training:** flow-matching action loss + `subtask_loss_weight` × cross-entropy on the subtask tokens. Subtask tokens use causal attention, and the actions see the true subtask. LoRA mode also adapts the VLM attention.
  - **Eval:** each action chunk scores all 11 subtasks by log-likelihood (constrained, so it always outputs a valid subtask), picks the best, then samples actions. `policy.last_subtask` holds the choice, which the server uses to update Done. Only cameras and joints are used, with no oracle data.
  - **Data:** `training/pi05_finetune/add_subtask_prompts.py` writes the per-frame task strings (`<task> || <done> || <subtask>`) into the prepared dataset. `training/pi05_finetune/make_pi05_subtask_base.py` makes the pretrained folder (pi05_base weights + our processors). `training/pi05_finetune/train_pi05.sh` runs both.
- **Run 1 (fallback, not scheduled):** a single task prompt, `POLICY=pi05`, on a fresh data dir.
- Keep the 30 fps data. **Don't drop frames**, which would change the control rate.
- Use action chunking (chunk of 50). Tune `n_action_steps` against the measured inference latency.
- **Fallback policy:** ACT (`training/ACT/01_train_act.ipynb`) or the official ACT baseline.

## Compute
- **RunPod A100 (training):** Secure Cloud, **Container Disk = 300 GB**, no network volume (peak use ~210 GB; raw and merged videos are ~90 GB each, and the raw copy is deleted after merging). The container disk is **erased on Stop**, so never stop mid-run: wait for the last `uploaded checkpoint` log line, then Terminate. A new pod re-downloads the data (~1–2 h). Set `HF_TOKEN` (write token) as a pod secret. Data comes straight from Hugging Face. RunPod pods **can't run Docker**, so there's no sim or image building there.
  ```bash
  cd /workspace && git clone <repo> sgeai-2027-ecm087 && cd sgeai-2027-ecm087 && git checkout chengyee/feat/data_labelling
  bash training/pi05_finetune/setup.sh                       # venv on the volume, checks GPU / HF token / PaliGemma access
  tmux new -s train
  bash training/pi05_finetune/train_pi05.sh                  # data prep -> 200-step smoke test -> 30k steps (resumes if re-run)
  ```
  - Checkpoints (every 5k steps, `pretrained_model` only) are uploaded to `sgeai-ecm087/ecm087-checkpoints/<run>/<step>`. Once uploaded, all but the newest checkpoint are deleted locally. The log is `/workspace/outputs/<run>.log`.
  - Defaults: bf16, gradient checkpointing, batch 32, 30k steps, lr 2.5e-5 cosine (pi05 preset). On a GPU under 80 GB the script switches to LoRA r=32 with a frozen vision encoder. If the smoke test runs out of memory, use `BATCH=16`.
- **Laptop (labelling):** an overnight streaming extraction of the raw archives. Run `python data_processing/extract_states.py --workers 6` in `tmux`. It needs working DNS in WSL, an HF read token (`hf auth login`), sleep turned off, ~2 GB for the output, and temp space of up to 20 GB per worker (the largest HDF5 is 19 GB).
- **5060 Ti PC, RTX 5060 Ti 16 GB (sim + eval + Docker build):**
  - Check early that the Isaac Sim version in the image supports Blackwell (sm_120).
  - 16 GB is shared between the sim and pi0.5 inference (about 7 GB in bf16), so measure it.
  - The submission image (~15 GB+) is built here, not on GitHub Actions.

## Simulator (evaluation)
- Docker tag `robofinals:ecm2027-chamber-service-1fd0e3ea9` (16 GB `docker save` archive, ~53 GB loaded). Use `docker load`, not `docker import`.
- Source: `github.com/rocochallenge/ecm2027_sim_track`, branch `opensource/chamber-service-teleop-eval`, commit `1fd0e3ea9`.
- Linux amd64, NVIDIA GPU with RT cores + NVIDIA Container Toolkit, X11 passthrough. Headless isn't validated.
- Inside the container: workdir `/workspace/robofinals`, Python `/opt/conda/envs/robofinals/bin/python`.
  - Sim: `bash scripts/run_eval_env.sh`
  - Policy: `python -m robofinals.applications.eval.entrypoints.policy --config <policy-config.yml>`
  - **Read `/workspace/robofinals/docs/CHAMBER_SERVICE_EVAL_DEPLOYMENT.md` first.**
- Our external IPC client is `sim/policy_server.py` (`EnvService`, `127.0.0.1:50000`, authkey `lightwheel`).
- From `docs/CHAMBER_SERVICE_EVAL_DEPLOYMENT.md` (14 Dec):
  - The IPC whitelist is `attach`, `reset`, `step`, `get_metadata` and `close`.
  - The **observation has robot state, end-effector poses, the grippers and the cameras only**. There are no object poses, contacts or scores, so the policy has to infer from images which wipe faces are done.
  - **Both 20-dim (wheels, as in the dataset) and 19-dim (`[vx, vy, wz]`) actions are accepted.** Metadata reports `actions_dim: 19`; don't truncate a 20-dim head because of it.
  - The score is written by the sim to `eval_result/chamber_service_metrics.json`.
  - There is a 900 s sim-time timeout and no wall-clock watchdog.
- Episode timeout: 900 s of sim time.

```bash
hf download sgeaichallenge/ecm2027_sim_data --repo-type dataset \
  --include 'docker/chamber_service/1fd0e3ea9/*' --local-dir ./ecm2027_sim_data
cd ecm2027_sim_data/docker/chamber_service/1fd0e3ea9
sha256sum -c robofinals_ecm2027-chamber-service-1fd0e3ea9.tar.gz.sha256
docker load -i robofinals_ecm2027-chamber-service-1fd0e3ea9.tar.gz
```

## Task list (in order; A–C run in parallel)
0. **Find out how submissions work:** the deployment doc, the portal and Discord. Then submit the official ACT baseline.
1. **Sim sanity check** on the 5060 Ti with a dummy hold-position policy. Measure VRAM with pi05 loaded.
2. **Replay test:** one episode's `action` open-loop in the sim. This confirms the end-effector pose format, quaternion order, gripper sign and wheel units.
3. **A. Labelling:** `extract_states.py` (tested on batch2, then overnight on everything) → `label_subtasks.py` → QC contact sheets.
4. **B. Data prep on RunPod:** download the LeRobot batches 1–4, drop frozen-state episodes, merge (`aggregate_datasets`), apply the state subset, recompute quantile stats, hold out 5%.
5. **C. pi05 run 2** (`pi05_subtask`): a 200-step smoke test, then the full run. Track the per-subtask accuracy on the holdout episodes.
6. **Policy server:** add `pi05_subtask` to `sim/policy_server.py`, plus the state subset, the task string with the Done memory (`subtasks.update_done`, with hysteresis so one bad prediction can't mark a subtask done), and logging of the chosen subtask. Build the offline Docker image with the weights, the plugin and the PaliGemma tokenizer baked in.
7. **Eval harness:** N=10 episodes in the sim, scored per subtask. Judge every change by this, not by training loss.
8. **Improve run 2:** target weak subtasks (e.g. oversample wipe and install), tune `subtask_loss_weight`, and try knowledge insulation or RA-BC (see the research doc).

## Conventions
- Change one thing per experiment.
- Raw data and decoded frames live on the training machine or scratch, never in the repo.
- Treat downloaded archives as untrusted: extract only the expected filenames and reject absolute or `..` paths.
- **Never commit datasets or weights.** Checkpoints go to the private HF repo `sgeai-ecm087/ecm087-checkpoints`, named `<run>/<step>`.
- Work on a branch (`<name>/<topic>`) and open a pull request into `main`; don't push untested changes to `main`.
- LeRobot 0.6.1 gotchas: pin `av>=15,<16` and `packaging>=24.2,<26`, and always pass `--tolerance_s=0.001` to `lerobot-train` (30 fps timestamps fail the default check).
- **Don't `git pull` on the pod while `train_pi05.sh` is running**: bash reads the script as it goes, so changing it mid-run can break the run. Pull before (re)starting it.

## Open questions
- Submission format and rules (step 0).
- PaliGemma licence access on Hugging Face (`google/paligemma-3b-pt-224`): accept it now.
- Does the sim image run on the RTX 5060 Ti (Blackwell)?
- Mapping of the 77 state dims to joint names, for the state subset.

## Links
- Challenge: https://nrp.gov.sg/SGEAIchallenge/ · Discord: https://discord.gg/rJWc3XxrSZ
- Shared checkpoints: https://huggingface.co/sgeai-ecm087/ecm087-checkpoints
- Dataset: https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data
- Sim source: https://github.com/rocochallenge/ecm2027_sim_track (branch `opensource/chamber-service-teleop-eval`)
