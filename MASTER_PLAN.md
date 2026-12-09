# SG EAI Challenge (ECM 2027) — Master Plan for Team `ECM-087`

> **Repo:** `sgeai-2027-ecm087`  
> **Primary Stack:** Google Colab Pro (A100/L4) + Hugging Face Hub + GitHub (+ GitHub Actions) — **\$0 extra cloud cost, 0 GB local laptop storage**  
> **Optional Upgrade Path:** RunPod (training) / Full Linux GPU VM (local simulator eval)  
> **Phase 1 Cutoff:** **31 December 2026** | **Phase 2 Onsite Finals:** **20 March 2027 (Singapore, RoboSG! 2027)**

---

## 1. Challenge Overview & Official Links

* **Competition:** Singapore Embodied AI Challenge for Manufacturing (ECM 2027 / SEA Challenge)
* **Organisers & Sponsors:** NTU (PINE Lab), A\*STAR, National Robotics Programme (NRP); Title Sponsor: Micron Technology.
* **Prize Pool (SGD 88,000):** Champion SGD 50,000 | 1st Runner-Up SGD 20,000 | 2nd Runner-Up SGD 10,000 | 4th SGD 4,000 | 5th & 6th SGD 2,000 each (+ travel subsidy for shortlisted overseas finalists).
* **Robot Platform:** **GalBot G1** (dual 7-DoF arms, 2 grippers, 4-wheel mobile base, egocentric + left/right wrist cameras).
* **Official Links:**
  * Challenge Portal: https://nrp.gov.sg/SGEAIchallenge/
  * Hugging Face Org: https://huggingface.co/sgeaichallenge
  * Official App Repo: https://github.com/rocochallenge/ecm2027_sim_track *(branch: `opensource/chamber-service-teleop-eval`)*
  * Official Discord: https://discord.gg/rJWc3XxrSZ
  * ECM 2027 FAQ Doc: https://docs.google.com/document/d/1BhqCn5QO8kWDkaibk2TsQPP3jNJ4uTyVRjx2UktMkZA/edit?usp=sharing

---

## 2. Task, Scoring & Leaderboard Bottlenecks

Policies are evaluated across **20 episodes**, **13 points per episode** (**260 points max**), with a **900s** per-episode simulation timeout. Submissions must be **offline Docker containers** (no internet access during eval).

| # | Subtask | Points | Share of Score | Top-3 Leaderboard Status (7 Dec 2026) |
| :-: | :--- | :-: | :-: | :--- |
| 1 | Open chamber lid *(lift ≥1 cm, stable open)* | 2 | 15.4% | **100%** (solved) |
| 2 | Remove old disk | 1 | 7.7% | **95–100%** (solved) |
| 3 | Place old disk in box | 1 | 7.7% | **95–100%** (solved) |
| **4** | **Wipe chamber** *(sponge + Floor, X−, X+, Y−, Y+)* | **6** | **46.2%** | **20–50%** *(Primary bottleneck!)* |
| **5** | **Install replacement disk** *(lift ≥1 cm, stable)* | **2** | **15.4%** | **15–45%** *(Secondary bottleneck!)* |
| 6 | Close chamber lid | 1 | 7.7% | **15–45%** *(Matches Subtask 5 exactly)* |

**Leaderboard Snapshot (7 Dec 2026 — 8 teams scored):**
* **#1 `ECM-254`:** 83.85% (218/260) — Subtasks 1–3: 100%, Wipe: 50% *(Floor 60%)*, Install: 45%, Close: 45%
* **#2 `manexus`:** 69.62% (181/260) — Subtasks 1–3: 95–100%, Wipe: 35%, Install: 30%, Close: 30%
* **#3 `MIC`:** 66.15% (172/260) — Subtasks 1–3: 100%, Wipe: 20%, Install: 15%, Close: 15%

**Strategic Takeaway:** Do not over-optimize Subtasks 1–3. Winning requires solving **Subtask 4 (Wipe Chamber)** and **Subtask 5 (Replacement Disk)**.

---

## 3. Hugging Face Datasets & Baseline Models

Only use the **ECM 2027** repos below. **Skip** all legacy `rocochallenge2025`, `roco2`, `r1pro`, and `piper` repos (different robots/competitions).

| Hugging Face Repo | Contents & Specs | Use in Phase 1? |
| :--- | :--- | :--- |
| `sgeaichallenge/ecm2027_sim_data` | **900 successful episodes** across `batch1`–`batch4`. Includes `Roco_ChamberTask/` (raw HDF5, ~1.54 TB total), `Roco_ChamberTask_LeRobot_v30/` (compressed MP4+Parquet), and `docker/chamber_service/1fd0e3ea9/` (15 GiB eval simulator image). | **Yes** — start with `Roco_ChamberTask_LeRobot_v30/batch1` |
| `sgeaichallenge/ecm27_sim_track` | Official **LeRobot 0.6.1 ACT** checkpoints (`checkpoint-40000`, `45000`, `50000`) trained on `batch1` (173 episodes, 894,635 frames, 30 FPS). | **Yes** — use `checkpoint-50000` to fine-tune |
| `sgeaichallenge/ecm2027_real_data` | Real-world GalBot G1 demonstrations | **Not yet** (Phase 2 finals only) |

### Observation & Action Space (GalBot G1)
* **Inputs:** 3× `224×224` RGB views (egocentric, left wrist, right wrist) + **77-dim state** (`obs/joint_pos`).
* **Outputs:** **20-dim action** (7 left arm, 7 right arm, 1 left gripper, 1 right gripper, 4 wheels) — note: the eval simulator also supports 19-dim body-velocity actions.
* **Critical Data Warning:** **Never use `galbot.zip` inside `Roco_ChamberTask/batch2/`** — its `observation.state` is frozen/constant. Always verify `observation.state` varies across timesteps before training on any LeRobot batch; if frozen, convert from `galbot_success.hdf5`.

---

## 4. Zero-Local-Storage Cloud Architecture

| Role | Platform | Why |
| :--- | :--- | :--- |
| **Code, configs, `Dockerfile`, notebooks** | **GitHub** (`sgeai-2027-ecm087`) | Free; lightweight (`.gitignore` blocks all data & weights) |
| **Datasets & your trained checkpoints** | **Hugging Face Hub** (`<your-hf>/ecm087-checkpoints`) | Free; fast downloads straight to Colab/cloud |
| **Training** | **Google Colab Pro (A100 / L4)** *(default)* or **RunPod** *(optional upgrade)* | Uses Colab Pro you already have; no laptop GPU/SSD needed |
| **Docker Image Build** | **GitHub Actions** *(free)* | Colab has no Docker daemon; GitHub Actions builds & pushes offline containers to `ghcr.io` |
| **Simulator Evaluation** | **Official ECM 2027 Eval Server** *(default)* | Skip renting a Linux GPU VM unless debugging a container crash |

> **Note on Google Drive:** Free Drive only has 15 GB (raw HDF5 is 1.54 TB), and Drive I/O is slow for training. Prefer downloading compressed `Roco_ChamberTask_LeRobot_v30` batches straight into Colab's fast `/content` SSD, and push checkpoints to Hugging Face. If you still want to mirror subsets to Google Drive without using laptop disk, run `notebooks/download_to_gdrive.ipynb` in Colab.
>
> **Note on Neoclouds (if you upgrade later):** Standard **RunPod Pods** run inside Docker (great for training with a 300–500 GB Network Volume, ~\$0.40/hr for RTX 4090, but **cannot** run `docker load`). To run the official `robofinals` simulator locally, use a **full Linux GPU VM** (Lambda Labs, Vast.ai VM, DigitalOcean GPU Droplet, or NRP baseline compute) with ≥150 GB disk (image is 15 GiB compressed / 52.7 GB extracted).

---

## 5. Step-by-Step Execution Plan

### Phase 0: Admin, Repo & Hugging Face Setup (Day 1 — Dec 9)
1. **Check Discord & FAQ** for:
   * Team `ECM-087` **baseline compute allocation** (free compute from NRP).
   * Exact submission format (Docker registry URL like `ghcr.io/...` vs `.tar.gz`) and daily submission quota.
2. **Create GitHub repo `sgeai-2027-ecm087`** (empty, no README) at https://github.com/new and push this scaffold:
   ```powershell
   cd C:\Users\User\.gemini\antigravity\scratch\sgeai-2027-ecm087
   git add .
   git commit -m "Initial scaffold and master plan for Team ECM-087"
   git remote add origin https://github.com/<your-username>/sgeai-2027-ecm087.git
   git push -u origin main
   ```
3. **Create Hugging Face Write Token & Private Checkpoint Repo:**
   * Token: https://huggingface.co/settings/tokens
   * Private model repo: `<your-hf-username>/ecm087-checkpoints`
4. **Review the official policy interface:**
   * Inspect `https://github.com/rocochallenge/ecm2027_sim_track` (`opensource/chamber-service-teleop-eval` branch) to match the exact `policy-config.yml` and entrypoint:
     ```bash
     python -m robofinals.applications.eval.entrypoints.policy --config <policy-config.yml>
     ```

---

### Phase 1: Colab Pro Setup & Data Sanity Check (Days 2–3 — Dec 10–11)
1. Open [Google Colab](https://colab.research.google.com/) → **Runtime → Change runtime type → A100 (or L4) GPU**.
2. Clone your repo & install dependencies in Colab:
   ```bash
   !git clone https://github.com/<your-username>/sgeai-2027-ecm087.git
   %cd sgeai-2027-ecm087
   !pip install -q -r requirements.txt "huggingface_hub[hf_transfer]"
   import os
   os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
   ```
3. Download the **official ACT baseline** + **compressed `batch1`** directly to Colab's fast `/content` disk:
   ```bash
   !python scripts/download_data.py --mode starter --dest /content/data
   !python scripts/download_data.py --mode lerobot_batch1 --dest /content/data
   ```
4. **Mandatory State Sanity Check** (verify `observation.state` is not frozen before training):
   ```python
   import glob, pyarrow.parquet as pq, numpy as np
   files = glob.glob("/content/data/ecm2027_sim_data/Roco_ChamberTask_LeRobot_v30/batch1/**/*.parquet", recursive=True)
   tbl = pq.read_table(files[0])
   states = np.stack(tbl["observation.state"].to_pylist())
   print("Shape:", states.shape, "Std across time:", states.std(axis=0).max())
   assert states.std(axis=0).max() > 1e-4, "WARNING: observation.state is frozen!"
   ```

---

### Phase 2: First Baseline Submission via Free Docker Build (Days 3–4 — Dec 11–12)
Before spending GPU hours training, get Team `ECM-087` on the leaderboard using `sgeaichallenge/ecm27_sim_track/checkpoint-50000`:
1. Match `Dockerfile` and `src/policy_server.py` in `sgeai-2027-ecm087` to the official interface in `https://github.com/rocochallenge/ecm2027_sim_track`.
2. Bake the checkpoint into the Docker image (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) using **GitHub Actions** (free) pushing to `ghcr.io/<your-username>/sgeai-2027-ecm087:baseline`.
3. Submit to the official ECM 2027 evaluation portal and record your baseline per-subtask scores (Subtasks 1–6).

---

### Phase 3: Fine-Tune on All 4 Batches & Beat the Bottlenecks (Days 5–17 — Dec 13–25)
1. **Scale from 173 → 900 episodes (`batch1`–`batch4`):**
   * The official baseline was only trained on `batch1` (173 episodes).
   * In Colab Pro, fine-tune starting from `checkpoint-50000` on `batch1`–`batch4` (either all together if compressed size fits in `/content`, or sequentially batch-by-batch, saving checkpoints to `<your-hf-username>/ecm087-checkpoints` every 2,500–5,000 steps).
   * *Optional:* If Colab disconnects slow you down, spin up a **RunPod RTX 4090 + 300 GB Network Volume** for 1–2 days to train across all 4 batches continuously.
2. **Targeted Engineering for Subtasks 4 & 5:**
   * **Action Chunking & Temporal Ensembling:** Tune `chunk_size` (default 100) and `n_action_steps` (try tighter closed-loop control / temporal ensembling) for better contact accuracy during wiping (Subtask 4) and disk insertion (Subtask 5).
   * **Subtask-Weighted Sampling:** Oversample frames from Subtask 4 (Wipe Chamber) and Subtask 5 (Replacement Disk) so the policy allocates more capacity to the 8/13 points where teams fail.
   * **Data Augmentation:** Mild color jitter / random crop on wrist cameras to prevent overfitting.
   * **Model Upgrade (if ACT plateaus ~70%):** Fine-tune a stronger VLA such as **OpenPI / π0.5** (used by the organizers in `sgeaichallenge/rocochallengeIROS2026-pi05-roco-umi-29999`) or **SmolVLA / Diffusion Policy**.
3. **Iterate via Official Eval:** Push every major checkpoint to Hugging Face → trigger GitHub Actions Docker build → submit to official eval → track per-subtask gains in `sgeai-2027-ecm087`.

---

### Phase 4: Final Offline Freeze & Submission (Days 18–22 — Dec 26–31)
1. Select your highest-scoring checkpoint from `<your-hf-username>/ecm087-checkpoints`.
2. Build the final offline Docker image (`HF_HUB_OFFLINE=1`, all weights baked in, zero external API calls).
3. *(Optional)* If you want a final 20-episode local verification before cutoff, rent a full Linux GPU VM for 2 hours (~\$1–\$3), load `robofinals:ecm2027-chamber-service-1fd0e3ea9`, and run with `docker run --gpus all --network none`.
4. **Submit your final image by Dec 29–30** (24–48 hours before the **31 Dec 2026** deadline).

---

## 6. Files in This Repository (`sgeai-2027-ecm087`)

* `MASTER_PLAN.md` — This unified playbook.
* `README.md` — Quick-start commands for the repo.
* `.gitignore` — Prevents accidentally committing datasets, videos, or multi-GB weights.
* `requirements.txt` — Core Python dependencies (`lerobot==0.6.1`, `huggingface_hub`, `h5py`).
* `scripts/download_data.py` — Selective Hugging Face downloader (`starter`, `lerobot_batch1`, `lerobot_all`, `raw_batch1`).
* `notebooks/download_to_gdrive.ipynb` — Google Colab notebook to stream HF → Google Drive (0 GB laptop disk).
* `Dockerfile` & `src/policy_server.py` — Offline submission container template.
