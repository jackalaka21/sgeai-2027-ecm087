# RoboSG! 2027: Chamber Service with pi0.5 (Team ECM-087)

Team ECM-087's entry in the **Singapore Embodied AI Challenge for Manufacturing (RoboSG! 2027)**, simulation round.
Team: [jackalaka21](https://github.com/jackalaka21), [Hans-nn](https://github.com/Hans-nn), [ChengYeeYu](https://github.com/ChengYeeYu).
A mobile two-armed robot (Galbot) has to service a machine chamber: open the lid, take out the old part, pack it,
wipe the 5 inside faces, install a new part and close the lid. That is one long task of 2–4 minutes.

We fine-tune **pi0.5**, a vision-language-action model, on the 900 simulation demonstrations. We extend it so that
it also predicts which subtask it is on and remembers which ones are done. The policy ships as an offline Docker
image that speaks the organisers' gRPC evaluation protocol.

## Highlights
- **Subtask labels without manual annotation.** Rules read the simulator's ground-truth object states (lid joint,
  part and sponge poses) to find where each subtask ends. The 5 wipe faces use the official scorer's geometry.
  899 of 900 episodes are valid. ([data_processing/](data_processing/))
- **pi0.5 with subtask prediction and memory.** The prompt carries a *Done* list of finished subtasks, because the
  camera can't show which walls are already wiped. The model writes its current subtask and then acts on it. In
  training, the Done list is randomly corrupted, so the model copes with its own mistakes at evaluation time
  (exposure bias). This is packaged as a LeRobot plugin, `pi05_subtask`. ([lerobot_plugin/](lerobot_plugin/))
- **Per-subtask LoRA adapters.** A small adapter trained only on one subtask's frames, here "open the lid". The
  base model picks the subtask, and the adapter acts while that subtask is confirmed.
  ([training/](training/), [sim/](sim/))
- **Evaluation client.** One gRPC client handles however many parallel environments the evaluator runs. Each
  environment has its own action queue and subtask memory, with hysteresis on subtask switches; environments that
  re-plan together share one batched forward pass. It was tested against the organisers' own server code.
  ([sim/grpc_client.py](sim/grpc_client.py))
- **Reproducible training on rented GPUs.** One resumable command takes a fresh pod from data prep to a 200-step
  smoke test to the full run, uploading every checkpoint to Hugging Face. ([training/](training/))

## Repository layout
One folder per machine, named after the job done there. Run commands from the repo root. **Each folder's
`README.md` lists every file and how to run it.**

| Folder | Machine | What it does |
|---|---|---|
| [`data_processing/`](data_processing/) | laptop | Raw sim recordings (1.6 TB, streamed) → ground-truth states → subtask labels, plus contact sheets to check them by eye |
| [`dataset/`](dataset/) | shared | The label CSV (one row per episode) and its column reference |
| [`lerobot_plugin/`](lerobot_plugin/) | shared | The `pi05_subtask` model: subtasks and Done rule, prompt and tokenizer, subtask loss and subtask choice at eval |
| [`training/`](training/) | RunPod A100 80 GB | Dataset prep (4 batches merged, 16-dim state, quaternion fixes, holdout), full fine-tune or LoRA, per-subtask adapters |
| [`sim/`](sim/) | RTX 5060 Ti PC | Runs the organisers' sim, our policy client, timing and connection checks, and builds the submission image |
| [`docs/`](docs/) | | Reading list on long-horizon policies and what we took from each paper |

## The task and how it is scored
11 subtasks in a fixed order, except the wipes: open the lid, take out the old part, pack it, pick up the sponge,
wipe the floor and walls X−, X+, Y−, Y+ (any order), install the new part, close the lid.

Each episode scores 13 points: open 2, extract 1, pack 1, **wipe 6** (sponge lifted, plus 1 per face), install 2,
close 1. Stages are gated, so a stage only counts once the previous one is complete. **A missed wipe face therefore
costs up to 9 of 13 points**, which is why the policy needs a memory of which faces are done. The leaderboard runs
20 episodes, 260 points in total.

## Robot, observations and actions
- **Robot:** Galbot-Mobile with two 7-joint arms, parallel grippers and an omni-wheel base. The sim controls at 50 Hz;
  the demonstrations are at 30 fps.
- **Observations:** a head camera (480×640) and two wrist cameras (224×224), plus 77 joint positions (relative to the
  default pose). There are no object poses or scores, so progress has to be inferred from images and the Done memory.
- **State used by the model:** 16 of the 77 joints: left arm `[50,53,55,57,59,61,63]`, right arm
  `[51,54,56,58,60,62,64]`, grippers `65`, `69`. Most of the other dims are wrapping omni-wheel rollers and mirrored
  finger joints.
- **Action (20-dim):** the absolute end-effector pose of each arm (xyz + quaternion) in the robot base frame, two
  binary grippers (−1 closes) and 4 wheel commands.

## Data
[`sgeaichallenge/ecm2027_sim_data`](https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data): 900
successful teleoperated episodes in 4 batches (173 / 227 / 200 / 300).
- **LeRobot v3.0 copy (~92 GB):** the training data. State, action and 3 videos per episode, 4.2k–7.6k frames.
- **Raw HDF5 archives (~1.6 TB):** used only for labelling. We stream each archive, keep the `states/` group
  (~2 MB per episode) and discard the rest.
- **Frame alignment:** the LeRobot conversion drops the first raw frames (`lerobot_t = hdf5_t - offset`). The offset
  is 8 for batches 1, 3 and 4, found by matching actions exactly. Batch 2's conversion reports give it as 0 or 9 per
  episode.

**Labelling rules** (`data_processing/label_subtasks.py`), with objects identified by role:
1. Open: the lid joint reaches about 90% open.
2. Take out: the old part is lifted out of the chamber.
3. Pack: the old part comes to rest in the box.
4. Wipe: until the sponge is put down for the last time. Each face counts as credited after 0.5 s of contact, using
   the scorer's cavity geometry. 224 of 227 batch-2 demos credit all 5 faces, in 38 different orders.
5. Install: the new part is seated, the gripper has released it, and the hand has moved more than 5 cm away.
6. Close: the lid is closed.

## Approach
- **Model:** LeRobot `pi05` from `lerobot/pi05_base`, fully fine-tuned in bf16 on 1× A100 80 GB (batch 32, 20k
  steps, cosine learning rate). A 16-dim state, action chunks of 50.
- **Prompt:** `Task: <task>. Done: <finished subtasks>, State: <bins>; Subtask: <subtask>; Action:`. Training adds a
  cross-entropy loss on the subtask tokens to the flow-matching action loss. At eval, the model scores all 11
  subtask names by likelihood and takes the best, so it always outputs a valid subtask.
- **Done noise:** in 12% of training samples, one Done item is dropped or a wrong one added, while the true subtask
  stays the target.
- **At eval:** a subtask switch counts only once it wins 3 of the last 5 re-plans. Earlier fixed-order subtasks are
  then filled in, and the policy executes 25 of each 50 predicted actions before re-planning.
- **Adapters:** LoRA r=32 on the action expert and the VLM attention, trained on one subtask's frames from the 20k
  checkpoint, with the same normalisation stats as that checkpoint.

## Submission
The submitted image contains the 20k checkpoint, the "open the lid" adapter and the PaliGemma tokenizer, and it
runs offline. The evaluator starts it with `ECM27_EVAL_ENDPOINT=<host:port>`, and it connects over gRPC
([protocol](https://github.com/rocochallenge/ecm2027_sim_track#policy-evaluation)). Build, test and upload steps
are in [sim/README.md](sim/README.md#submission-image).

## Conventions
- Never commit datasets or weights: checkpoints go to the private HF repo `sgeai-ecm087/ecm087-checkpoints` as
  `<run>/<step>`.
- Treat downloaded archives as untrusted: extract only the expected files and reject absolute or `..` paths.
- Change one thing per experiment, and judge it by the sim score, not the training loss.
- LeRobot 0.6.1 needs `av>=15,<16`, `packaging>=24.2,<26` and `--tolerance_s=0.001` (30 fps timestamps).
- Work on a branch (`<name>/<topic>`) and open a pull request into `main`.

## Links
- Challenge: https://nrp.gov.sg/SGEAIchallenge/
- Organisers' sim and evaluation protocol: https://github.com/rocochallenge/ecm2027_sim_track
- Dataset: https://huggingface.co/datasets/sgeaichallenge/ecm2027_sim_data
