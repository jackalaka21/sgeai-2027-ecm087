# sgeai-2027-ecm087

Team **ECM-087** repository for the **Singapore Embodied AI Challenge for Manufacturing (ECM 2027 / RoboSG! 2027)**.

## Architecture (Zero Local Storage Required)
- **GitHub (`sgeai-2027-ecm087`)**: Code, configs, `Dockerfile`, notebooks, and download scripts only.
- **Hugging Face Hub**: Source datasets (`sgeaichallenge/ecm2027_sim_data`) and trained checkpoints.
- **Compute**: Cloud GPU VM / Neocloud (RunPod, Vast.ai, Lambda, Lightning.ai, or NRP baseline compute allocation).

## Quick Start
1. **Download straight to Google Drive (no laptop storage):**
   Open `notebooks/download_to_gdrive.ipynb` in Google Colab and run all cells.
2. **Download directly on a Linux GPU VM / Neocloud:**
   ```bash
   pip install -r requirements.txt
   python scripts/download_data.py --mode starter --dest data
   python scripts/download_data.py --mode lerobot_batch1 --dest data
   ```
3. **Build offline submission Docker image:**
   ```bash
   docker build -t ecm087-submission:v1 .
   docker run --gpus all --network none ecm087-submission:v1
   ```
