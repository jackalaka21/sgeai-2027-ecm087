# sgeai-2027-ecm087

Team **ECM-087** repository for the **Singapore Embodied AI Challenge for Manufacturing (ECM 2027 / RoboSG! 2027)**.

* **Master Playbook:** [`MASTER_PLAN.md`](MASTER_PLAN.md)
* **Team Collaboration Guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
* **Experiment Tracker:** [`configs/phase3_experiments.yaml`](configs/phase3_experiments.yaml)
* **Shared Hugging Face Checkpoint Repo:** https://huggingface.co/sgeai-ecm087/ecm087-checkpoints

---

## All 4 Policy Notebooks (1-Click Open in Colab Pro — 0 GB Laptop Storage)

| # | Policy Family | Notebook | Best For |
| :-: | :--- | :--- | :--- |
| 0 | **Phase 1 Smoke Test (ACT Baseline)** | [Open in Colab](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/train_act_colab.ipynb) | Fast 10-episode pipeline sanity check |
| **1** | **Upgraded ACT (Pretrained ResNet-34 @ 480×640, 900 eps)** | [Open in Colab](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/train_phase3_all_batches_colab.ipynb) | Strong, fast full-dataset baseline |
| **2** | **Diffusion Policy (`n_obs_steps=2`, ResNet-34)** | [Open in Colab](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/train_diffusion_colab.ipynb) | Multi-modal grasping & wiping (Subtask 4) |
| **3** | **SmolVLA (Pretrained VLM + Flow-Matching)** | [Open in Colab](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/train_vla_smolvla_colab.ipynb) | 3D visual alignment (Subtask 5) & Phase 2 sim-to-real |
| **4** | **Hierarchical 3-Expert Stage-Specialist Policy** | [Open in Colab](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/train_hierarchical_experts_colab.ipynb) | Solving Subtask 4 perceptual aliasing + Subtask 5 precision |

*(Optional: [`notebooks/download_to_gdrive.ipynb`](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/download_to_gdrive.ipynb) streams datasets directly from Hugging Face → Google Drive.)*

---

## Phase 2 — Free Offline Docker Build via GitHub Actions
1. Add repository secret **`HF_READ_TOKEN`** at **Settings → Secrets and variables → Actions**.
2. Go to **Actions → Build & Push Offline Submission Docker Image → Run workflow**.
3. Enter `hf_model_repo`, `hf_subfolder`, and `image_tag` → publishes `ghcr.io/jackalaka21/sgeai-2027-ecm087:<tag>` with `HF_HUB_OFFLINE=1` and verified `EnvService` IPC client ([`src/policy_server.py`](src/policy_server.py)).
