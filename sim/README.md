# sim/ — run the organisers' sim, test our policy, build the submission image (5060 Ti PC)

Runs on the **RTX 5060 Ti 16 GB PC**, under native Linux: **not WSL**, because the sim needs Vulkan and NVIDIA Vulkan does not work inside WSL. It needs Docker + the NVIDIA Container Toolkit, a desktop **display** (the sim opens a window; headless mode isn't validated), ~80 GB free, and an HF token (`hf auth login`): our checkpoints are private and the PaliGemma tokenizer is gated.
Not on the laptop: pi0.5 is too big for it. Run every command from the repo root.

## Files
| File | What it does | When to run it |
|---|---|---|
| `setup_sim.sh` | Downloads the organisers' sim image from HF (`sgeaichallenge/ecm2027_sim_data`, 16 GB), checks its checksum, loads it into Docker (~53 GB) and tests the GPU inside it. You don't need the organisers' GitHub repo: the image already contains their code | **Once** |
| `build_policy.sh` | No arguments: builds our dev policy image `ecm087-policy:dev` (Python 3.12, PyTorch for CUDA 12.8, LeRobot 0.6.1, our plugin; ~10 GB). `submit …`: builds a **submission image** with a checkpoint and the tokenizer inside, which runs offline | Dev image: once, and again if `requirements.txt` changes. Submit: per submission |
| `run_sim.sh` | Starts the organisers' sim, unchanged. It waits for a policy on `127.0.0.1:50000`, writes the score to `sim/eval_result/chamber_service_metrics.json` when the policy disconnects, then **exits**. `GRPC=1` = the leaderboard's gRPC protocol (settings in `chamber_server.json`), to test a submission image; it stops with a message if the sim image predates gRPC | Terminal 1, before every test |
| `run_policy.sh` | Runs our code in the dev image next to the running sim, with this repo mounted (no arguments = `policy_server.py` with `deploy.yaml`). `--image <tag>` runs a submission image exactly as built, against a `GRPC=1` sim | Terminal 2 |
| `check_sim.sh` / `check_sim.py` | Connection test, no model: connects, resets once, prints every observation key and shape, saves the camera images to `sim/eval_result/` | First time, and if observations look wrong |
| `replay_check.sh` / `replay_check.py` | Timing test, no model: replays a recorded demo with each action held for 1 and for 2 sim steps, and compares the arm joints with the demo. The better one goes into `model.action_repeat` in `deploy.yaml`. Also shows if the wheel and gripper units are right | Once, before trusting any score |
| `grpc_client.py` | **The submission image's entrypoint**: our policy over the leaderboard's gRPC protocol (`ECM27_EVAL_ENDPOINT`, no arguments). Handles the N environments the evaluator picks (one queue and Done memory each, one batched forward pass for those that re-plan together), per-subtask adapters, episode resets and the evaluator's wall-clock resets. Reuses `policy_server.py`'s code | In the submission image |
| `ecm27_grpc/` | The organisers' protocol files (`policy_v1.proto`, `policy_v1_pb2.py`, `PolicyClient`), copied unchanged (MIT) | Used by `grpc_client.py` |
| `chamber_server.json` | The evaluator config for `GRPC=1 bash sim/run_sim.sh` (1 environment, scene 04) | |
| `policy_server.py` | **Our policy driving the sim** (the older sim image's IPC protocol, for local tests). Loads a checkpoint (local folder or `hf://…`) with its saved processors, feeds the 3 cameras and the 16-dim state subset, sends 20-dim actions. For `pi05_subtask` it keeps the Done memory (a subtask switch needs 3 of the last 5 re-plans). Supports `pi05_subtask`, `pi05`, `act` | Through `run_policy.sh` |
| `deploy.yaml` | Server settings: policy type, checkpoint, task text, `n_action_steps`, hysteresis, `action_repeat`, which sim key feeds each model input, number of episodes | Edit before a run; baked into submission images |
| `Dockerfile`, `requirements.txt` | The policy image (dev and submission targets) | Used by `build_policy.sh` |
| `bake_model.py` | Build-time helper: copies the checkpoint, the adapters (`ADAPTERS=…`) and the tokenizer into a submission image and checks they load with no internet | Used by `build_policy.sh submit` |
| `SUBMISSION_README.md` | The README to put next to the image archive on HF: how to run it, CPU / GPU / GPU-memory needs | Per submission |
| `eval_result/` | Output: scores, per-step logs, camera images. Not in git | |

## First-time setup
```bash
hf auth login                 # the team HF token
bash sim/setup_sim.sh
bash sim/build_policy.sh
```

## Running a test: two terminals
The sim **exits after every run**, so start it again in terminal 1 before each command in terminal 2.

**Terminal 1**, wait until it says it is waiting for a policy (the first start can take minutes):
```bash
bash sim/run_sim.sh
```
**Terminal 2**, in this order the first time:
```bash
bash sim/check_sim.sh         # 1. connection test
bash sim/replay_check.sh      # 2. timing test -> set model.action_repeat in deploy.yaml
bash sim/run_policy.sh        # 3. the organisers' baseline ACT (deploy.yaml default) -> reference score
```
**A pi0.5 checkpoint** (the first run downloads it into `~/.cache/ecm087-policy-hf`):
```bash
bash sim/run_policy.sh python sim/policy_server.py --policy-type pi05_subtask --n-action-steps 25 --episodes 1 \
    --checkpoint hf://sgeai-ecm087/ecm087-checkpoints/pi05-run2-subtask/020000/pretrained_model
```
Checkpoints are at `…/pi05-run2-subtask/<step>/pretrained_model`, with `<step>` = `005000`, `010000`, `015000`, `020000`. See the list at https://huggingface.co/sgeai-ecm087/ecm087-checkpoints.
**Per-subtask LoRA adapters** (`pi05_subtask`): `--checkpoint` is the plain checkpoint the adapters were trained on, and each `--adapter` names a subtask. At every re-plan the plain checkpoint picks the subtask (adapters off), then the adapter for the confirmed subtask, if any, produces the actions. Other subtasks run on the plain checkpoint. The log's `adapter` column shows which one acted (`-` = plain):
```bash
bash sim/run_policy.sh python sim/policy_server.py --policy-type pi05_subtask --n-action-steps 25 --episodes 10 \
    --checkpoint hf://sgeai-ecm087/ecm087-checkpoints/pi05-run2-subtask/020000/pretrained_model \
    --adapter "open the lid=hf://sgeai-ecm087/ecm087-checkpoints/pi05-lora-open-the-lid/005000/pretrained_model"
```
The server refuses an adapter whose normalisation stats differ from the plain checkpoint's (trained on a different dataset). Submission images bake adapters in with `ADAPTERS=…` (below).

Command-line flags override `deploy.yaml`: `--policy-type`, `--checkpoint`, `--episodes`, `--n-action-steps`, `--run-name`, `--config`.

## Results
- **Score:** `sim/eval_result/chamber_service_metrics.json`, written by the sim at the end. Its wipe score counts any 5 wipe contacts, but the leaderboard needs 5 *different* faces, so check the wipes by eye.
- **Per re-plan log:** `sim/eval_result/<run>/epNN.csv` with columns `sim_step, sim_time_s, predicted, confirmed, done, infer_ms, gpu_mem_gb`. It shows the subtask the model thinks it's on, the Done memory, inference time and GPU memory.
- **Live view:** the sim window shows the robot. Nothing records video: use a screen recorder (e.g. OBS) to keep one.

## Things to know
- **Episode length:** at most **900 s of sim time** (45,000 steps at 50 Hz). That is not wall-clock time: the sim pauses while the policy thinks, so slow inference only costs waiting time, never score. Wall time depends on how fast the sim renders. Measure it on the first ACT run.
- **VRAM (16 GB, shared):** pi0.5 needs ~8 GB of weights (bf16) + ~1 GB while running. Whether it fits depends on the sim's own use: measure it with `watch -n 1 nvidia-smi` during the ACT run. sim + 9.5 GB must stay under ~15.5 GB.
- **Why the policy runs in a container:** the sim sends camera images as PyTorch shared-memory tensors whose handles pass through a socket in its temp folder. `run_sim.sh` and `run_policy.sh` both use `/tmp/ecm087-ipc` as `TMPDIR`. For the same reason, the sim and the policy can't be on different PCs.
- **`n_action_steps`:** pi0.5 predicts 50 actions per re-plan. 25 is our default; fewer re-plans more often (more reactive, slower).

## Submission image
The leaderboard runs our image with no arguments and `-e ECM27_EVAL_ENDPOINT=<host:port>` on its own network; the entrypoint `grpc_client.py` connects to it over gRPC ([protocol](https://github.com/rocochallenge/ecm2027_sim_track#participant-policy-interface)). Build it only after `replay_check.sh` has set `action_repeat`, because `deploy.yaml` is baked in.

pi0.5 20k + the "open the lid" adapter (the adapter acts while the confirmed subtask is "open the lid"; from the first confirmed switch on, the plain checkpoint acts):
```bash
ADAPTERS="open the lid=hf://sgeai-ecm087/ecm087-checkpoints/pi05-lora-open-the-lid/005000/pretrained_model" \
  bash sim/build_policy.sh submit pi05_subtask hf://sgeai-ecm087/ecm087-checkpoints/pi05-run2-subtask/020000/pretrained_model 25 v2
```
Without `ADAPTERS`, the plain checkpoint does everything. Test it as built, then save it:
```bash
GRPC=1 bash sim/run_sim.sh                              # terminal 1: needs a sim image with gRPC (the script checks)
bash sim/run_policy.sh --image ecm087-submission:v2     # terminal 2: the log shows subtask switches and which adapter acts
docker save ecm087-submission:v2 | gzip > ecm087-submission-v2.tar.gz
```
Submit through the organisers' form: over 20 MB, so upload the archive and `SUBMISSION_README.md` to a private HF repo, give rocochallenge@gmail.com access, and put the link in the form.

The HF token reaches the build as a BuildKit secret and is not stored in the image. Build pi0.5 images on a PC with ~60 GB free disk: the image is about 30 GB.
