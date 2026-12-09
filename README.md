# sgeai-2027-ecm087

Team **ECM-087** (`jackalaka21`, `Hans-nn`, `ChengYeeYu`) repository for the **Singapore Embodied AI Challenge for Manufacturing (ECM 2027 / RoboSG! 2027)**.

* **Playbook & Audit Findings:** [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md)
* **3-Person Team Workflow:** [`docs/TEAM_WORKFLOW.md`](docs/TEAM_WORKFLOW.md)
* **Experiment & Leaderboard Tracker:** [`configs/experiments.yaml`](configs/experiments.yaml)
* **Shared Hugging Face Checkpoints:** https://huggingface.co/sgeai-ecm087/ecm087-checkpoints

---

## Repository Structure

```text
sgeai-2027-ecm087/
├── README.md                               # This hub (quick start + 1-click Colab links)
├── Dockerfile                              # Offline submission container (HF_HUB_OFFLINE=1)
├── requirements.txt                        # Exact pinned deps (lerobot 0.6.1, av 15.x, packaging <26)
├── .github/workflows/build-docker.yml      # Free GitHub Actions -> ghcr.io image builder
├── docs/
│   ├── MASTER_PLAN.md                      # Competition rules, leaderboard analysis & troubleshooting
│   └── TEAM_WORKFLOW.md                    # Branching, HF checkpoint naming & 3-person role split
├── configs/
│   ├── deploy.yaml                         # Runtime IPC, policy_type & stall-escape config
│   └── experiments.yaml                    # Shared experiment matrix & subtask score tracker
├── notebooks/                              # Run in Google Colab Pro (0 GB laptop disk used)
│   ├── 00_download_to_gdrive.ipynb         # Optional: stream HF -> Google Drive
│   ├── 01_train_act.ipynb                  # Policy #1: ACT (smoke test or full 900-ep ResNet-34)
│   ├── 02_train_diffusion.ipynb            # Policy #2: Diffusion Policy (n_obs_steps=2, ResNet-34)
│   ├── 03_train_smolvla.ipynb              # Policy #3: SmolVLA (pretrained VLM + Flow-Matching)
│   └── 04_train_hierarchical_experts.ipynb # Policy #4: Hierarchical 3-Expert + StageRouterMLP
├── scripts/
│   ├── download_data.py                    # Selective HF downloader for Linux VMs / RunPod
│   └── split_stages.py                     # Monotonic StageRouterMLP trainer for Policy #4
└── src/
    └── policy_server.py                    # Verified EnvService IPC client (ACT/Diffusion/SmolVLA)
```

---

## 1-Click Colab Pro Notebooks (Zero Laptop Storage)

| # | Notebook | Policy / Purpose | Open in Colab |
| :-: | :--- | :--- | :-: |
| **00** | `00_download_to_gdrive.ipynb` | Optional: stream HF datasets straight to Google Drive | [Open](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/00_download_to_gdrive.ipynb) |
| **01** | `01_train_act.ipynb` | **Policy #1 — ACT** (Pretrained ResNet-34 @ 480×640, 900 eps; has smoke-test toggle) | [Open](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/01_train_act.ipynb) |
| **02** | `02_train_diffusion.ipynb` | **Policy #2 — Diffusion Policy** (`n_obs_steps=2`, multi-modal wiping/grasping) | [Open](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/02_train_diffusion.ipynb) |
| **03** | `03_train_smolvla.ipynb` | **Policy #3 — SmolVLA** (Pretrained VLM + Flow-Matching for Subtask 5 & sim-to-real) | [Open](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/03_train_smolvla.ipynb) |
| **04** | `04_train_hierarchical_experts.ipynb` | **Policy #4 — Hierarchical 3-Expert** (StageRouter + 3 stage-tuned experts) | [Open](https://colab.research.google.com/github/jackalaka21/sgeai-2027-ecm087/blob/main/notebooks/04_train_hierarchical_experts.ipynb) |

---

## 3-Step End-to-End Workflow (\$0 Extra Cloud Cost)

1. **Train in Colab Pro (A100 / L4):** Open any notebook `01`–`04`, add your Hugging Face Write token as Colab Secret `HF_TOKEN`, and run all cells. Checkpoints auto-upload to `sgeai-ecm087/ecm087-checkpoints`.
2. **Build Offline Docker Image (Free on GitHub Actions):**
   * Add a Hugging Face Read token as repository secret **`HF_READ_TOKEN`** under **Settings → Secrets and variables → Actions**.
   * Run **Actions → Build & Push Offline Submission Docker Image**, passing `hf_model_repo`, `hf_subfolder`, and `image_tag`.
3. **Submit & Track:** Submit `ghcr.io/jackalaka21/sgeai-2027-ecm087:<tag>` to the official ECM 2027 portal and log per-subtask scores in [`configs/experiments.yaml`](configs/experiments.yaml).
