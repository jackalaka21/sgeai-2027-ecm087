# sgeai-2027-ecm087

Team **ECM-087** repository for the **Singapore Embodied AI Challenge for Manufacturing (ECM 2027 / RoboSG! 2027)**.

* **Master Playbook:** [`MASTER_PLAN.md`](MASTER_PLAN.md)
* **Team Collaboration Guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
* **Shared Hugging Face Checkpoint Repo:** https://huggingface.co/sgeai-ecm087/ecm087-checkpoints

---

## Phase 1 — Smoke Test on Colab Pro
1. Open [`notebooks/train_act_colab.ipynb`](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/train_act_colab.ipynb) in Colab Pro.
2. Run Cells 1–9 (10 episodes of `batch1`, uploads checkpoints to `sgeai-ecm087/ecm087-checkpoints`).

## Phase 2 — Build Offline Docker Submission Image (Free via GitHub Actions)
1. In GitHub repo **Settings → Secrets and variables → Actions**, add a repository secret named **`HF_READ_TOKEN`** (a Hugging Face Read token with access to `sgeai-ecm087/ecm087-checkpoints`).
2. Go to the **Actions** tab → **Build & Push Offline Submission Docker Image** → **Run workflow**.
3. Enter your `hf_model_repo`, `hf_subfolder` (e.g. `act-all4-aug-30k/030000/pretrained_model`), and `image_tag` (e.g. `v1`).
4. GitHub Actions builds the offline container (`HF_HUB_OFFLINE=1`) using [`Dockerfile`](Dockerfile) + [`src/policy_server.py`](src/policy_server.py) and publishes `ghcr.io/jackalaka21/sgeai-2027-ecm087:<tag>`.

## Phase 3 — Full 4-Batch (900 Episodes) Training & Subtask 4/5 Optimization
1. Open [`notebooks/train_phase3_all_batches_colab.ipynb`](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/train_phase3_all_batches_colab.ipynb) in Colab Pro (**A100** recommended; all 4 batches are ~44 GB total).
2. Track experiments and leaderboard subtask scores in [`configs/phase3_experiments.yaml`](configs/phase3_experiments.yaml).
