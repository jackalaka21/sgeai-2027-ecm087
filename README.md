# sgeai-2027-ecm087

Team **ECM-087** repository for the **Singapore Embodied AI Challenge for Manufacturing (ECM 2027 / RoboSG! 2027)**.

* **Master Playbook:** [`MASTER_PLAN.md`](MASTER_PLAN.md)
* **Team Collaboration Guide:** [`CONTRIBUTING.md`](CONTRIBUTING.md)
* **Shared Hugging Face Checkpoint Repo:** https://huggingface.co/sgeai-ecm087/ecm087-checkpoints

## Architecture (Zero Local Storage Required)
- **GitHub (`jackalaka21/sgeai-2027-ecm087`)**: Code, configs, `Dockerfile`, notebooks, and download scripts only.
- **Hugging Face Hub (`sgeai-ecm087/ecm087-checkpoints`)**: Shared private model checkpoints for the 3-person team.
- **Compute**: Google Colab Pro (A100/L4) for training + GitHub Actions for offline Docker builds (optional upgrade to RunPod / Linux GPU VM).

## Quick Start (Phase 1 — Colab Pro)
1. Open [Google Colab](https://colab.research.google.com/) → **File → Open notebook → GitHub → `jackalaka21/sgeai-2027-ecm087`** → select **`notebooks/train_act_colab.ipynb`**.
2. Set runtime to **A100** or **L4** GPU.
3. Add your Hugging Face **Write** token in Colab Secrets as `HF_TOKEN` (optional—otherwise the notebook prompts for login).
4. Run all cells to smoke-test fine-tuning on 10 episodes of `batch1` and upload checkpoints to `sgeai-ecm087/ecm087-checkpoints`.
