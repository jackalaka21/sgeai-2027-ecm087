# dataset/ — our subtask labels (shared)

Small data we produce ourselves. The training data itself (~86 GB of video) is downloaded straight from Hugging Face on the training pod and never stored in the repo.

| Path | What it is | In git? |
|---|---|---|
| `labels/subtask_boundaries.csv` | **The subtask labels.** One row per episode (900): the end frame of each subtask, the wipe faces with the frame each is credited, and validity flags. Made by `data_processing/label_subtasks.py`, used by `training/pi05_finetune/add_subtask_prompts.py` | Yes |
| `dataset_states/` | Extracted ground-truth states (one `.npz` per episode, ~2 MB) plus logs. Made by `data_processing/extract_states.py`. Also in the private HF dataset `sgeai-ecm087/ecm087-states` | No (local only) |

## CSV columns
| Column | Meaning |
|---|---|
| `batch`, `episode` | Which recording (`ChamberServiceTask_<id>` in `Roco_ChamberTask_LeRobot_v30/<batch>/`) |
| `T`, `hdf5_offset`, `T_hdf5` | Frame counts. `lerobot frame = hdf5 frame - hdf5_offset` |
| `t_open`, `t_removed`, `t_boxed`, `t_wiped`, `t_installed`, `t_closed` | LeRobot frame where each subtask **ends** |
| `t_sponge_pick` | When the sponge is first picked up (inside the wipe subtask) |
| `valid`, `flags` | Whether the episode is used in training, and why not if it isn't (e.g. `out_of_order`) |
| `wipe_credits`, `wipe_credit_order`, `wipe_segments`, `wipe_order`, `wipe_flags` | The 5 wipe faces (floor, X−, X+, Y−, Y+): the frame each would be credited by the official scorer, their order, and the frame ranges spent on each |
| `lid_max_rad`, `old_obj`, `new_obj` | Lid opening and which objects are the old and new part |

**Status:** 899 of 900 valid. The invalid one is a batch4 episode flagged `out_of_order`: the sponge was put down after the new part was installed. It is skipped in training.

Don't edit the CSV by hand: change the rules in `label_subtasks.py` and re-generate it.
