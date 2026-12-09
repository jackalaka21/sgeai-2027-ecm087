# Team `ECM-087` Collaboration Guide (3-Person Workflow)

## 1. Golden Rules
* **Never commit datasets or model weights** to GitHub (`data/`, `checkpoints/`, `*.hdf5`, `*.safetensors`, `*.mp4` are all gitignored).
* **Store all trained checkpoints on Hugging Face Hub** under our shared private repo (`<owner>/ecm087-checkpoints`) using clear run names:
  * Example: `act-batch1-lr1e5-step50k` or `act-all4-subtask4weight-step80k`
* **Log every experiment** in `configs/` (hyperparameters + HF checkpoint path + eval score).

## 2. Branching Workflow
Never push untested changes directly to `main`:
```bash
git checkout main
git pull origin main
git checkout -b <your-name>/<feature-or-exp>
# ... edit code / configs / notebooks ...
git add .
git commit -m "Describe change"
git push -u origin <your-name>/<feature-or-exp>
```
Open a Pull Request into `main` so teammates can review before merging.

## 3. Suggested 3-Person Role Split
1. **Data & Training Lead:** Manages `Roco_ChamberTask_LeRobot_v30` batches 1–4, state sanity checks, and ACT / VLA training runs on Colab Pro / RunPod.
2. **Policy & Subtask 4/5 Optimization Lead:** Focuses on action chunking, temporal ensembling, subtask-weighted sampling (Wipe Chamber & Replacement Disk), and architecture upgrades (e.g. OpenPI / π0.5).
3. **IPC Client, Docker & Submission Lead:** Wires the `multiprocessing.managers.BaseManager` IPC client (`127.0.0.1:50000`, `authkey=lightwheel`), maintains `Dockerfile` + GitHub Actions builds, and manages official leaderboard submissions.
