# lerobot_plugin/ — our `pi05_subtask` policy (shared)

Our model code, packaged as a **LeRobot plugin**. Once installed, LeRobot finds it automatically (because its name starts with `lerobot_policy_`), and `--policy.type=pi05_subtask` works in `lerobot-train` and when loading a checkpoint. Used by `training/` (RunPod) and `sim/` (5060 Ti); there is nothing to run here by itself.

**What it is:** pi0.5 that first **writes its current subtask** (one of 11, e.g. "wipe wall X+"), then acts on it, as in the pi0.5 paper's high-level inference. The prompt carries a **Done** memory of finished subtasks, because a camera frame can't show which walls were already wiped.

## Files (`lerobot_policy_pi05_subtask/lerobot_policy_pi05_subtask/`)
| File | What it does |
|---|---|
| `subtasks.py` | The 11 subtask names, per-frame labels from the label CSV, and the Done rule (`update_done`). The same rule is used for training labels and by the policy server at eval |
| `configuration_pi05_subtask.py` | Settings on top of pi0.5's: `subtask_loss_weight` (0.5), `tokenizer_max_length` (256), `lora_vlm`, `done_noise_p` (0.12) |
| `processor_pi05_subtask.py` | Builds the prompt `Task: <task>. Done: <done>, State: <bins>;\nSubtask: ` and, in training, the target `<subtask>;\nAction: `. Adds Done noise in training (an item dropped or added in 12% of samples), so the model copes with a wrong Done at eval |
| `modeling_pi05_subtask.py` | Training: flow-matching action loss + `subtask_loss_weight` × cross-entropy on the subtask words. Inference: scores all 11 subtasks, picks the most likely (so the output is always valid), then samples 50 actions. The choice is in `policy.last_subtask` |
| `__init__.py` | Registers the policy type and processor step with LeRobot |
| `../pyproject.toml` | Package definition (needs `lerobot[pi]==0.6.1`) |

## Install
`training/pi05_finetune/setup.sh` and the `sim/` Docker image install it for you. By hand, in an environment that already has LeRobot 0.6.1:
```bash
pip install --no-deps -e lerobot_plugin/lerobot_policy_pi05_subtask
python -c "import lerobot_policy_pi05_subtask"      # should print nothing
```
With `-e` (editable), changes to these files take effect without reinstalling.

## Changing it
- A change here affects **both** training and eval. A checkpoint must be run with the plugin version it was trained with, or the prompt won't match.
- `done_noise_p` is stored in the preprocessor config. After changing it, rebuild the base folder (`make_pi05_subtask_base.py`) before training.
- Test small changes on the laptop only with a tiny model: the full pi0.5 doesn't fit there.
