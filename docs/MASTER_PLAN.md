# SG EAI Challenge (ECM 2027) — Master Playbook (`Team ECM-087`)

> **Deadline:** Phase 1 Online Simulation closes **31 December 2026** | Phase 2 Onsite Grand Finals: **20 March 2027 (Singapore, RoboSG! 2027)**  
> **Prizes:** SGD 88,000 total (Champion: SGD 50,000 | 2nd: 20k | 3rd: 10k | 4th: 4k | 5th/6th: 2k)  
> **Official Links:** [NRP Portal](https://nrp.gov.sg/SGEAIchallenge/) · [HF Org](https://huggingface.co/sgeaichallenge) · [Official App Repo](https://github.com/rocochallenge/ecm2027_sim_track) · [Discord](https://discord.gg/rJWc3XxrSZ)

---

## 1. Task, Scoring & Where Teams Lose Points

20 evaluation episodes × **13 points/episode = 260 points max** (900s sim-time timeout per episode; offline Docker container with **no internet**). Stages are **gated sequentially** — Subtask 5 only unlocks after all 6 milestones of Subtask 4 succeed.

| # | Subtask | Points | Top-3 Score (7 Dec) | Strategic Focus |
| :-: | :--- | :-: | :-: | :--- |
| 1–3 | Open lid (2), Remove old disk (1), Place in box (1) | 4 | **95–100%** | Already solved |
| **4** | **Wipe chamber** *(sponge + Floor, X−, X+, Y−, Y+)* | **6 (46%)** | **20–50%** | **#1 bottleneck** — non-Markovian aliasing across 5 walls |
| **5** | **Install replacement disk** *(lift ≥1 cm, stable)* | **2 (15%)** | **15–45%** | **#2 bottleneck** — fine 3D wrist-cam alignment |
| 6 | Close chamber lid | 1 | 15–45% | Matches Subtask 5 exactly |

---

## 2. Verified Technical Audit Findings

1. **Exact IPC Protocol (`robofinals/distributed/proxy.py`):**
   * Policy container does **not** need Isaac Sim installed.
   * Connects via `BaseManager` registering **`"EnvService"`** (`127.0.0.1:50000`, `authkey=b"lightwheel"`), calling `attach`, `reset`, `step` (returns 5-tuple on wire), `get_metadata`, and `close` in `finally:`.
   * Simulator natively accepts **20-dim wheel actions** (`accepted_action_dims: [19, 20]`).
2. **Dataset Compression & Resolution (`sgeaichallenge/ecm2027_sim_data`):**
   * Raw HDF5 (`Roco_ChamberTask/batch1..4`): ~1.54 TB uncompressed.
   * Compressed LeRobot v3.0 (`Roco_ChamberTask_LeRobot_v30/batch1..4`): **~44 GB total** for all 900 episodes (~50 MB/ep, ~8.4 GB for `batch1`) — fits comfortably inside Colab Pro's **236 GB `/content` SSD**.
   * `first_person_camera_rgb` is **`480×640`**, left/right wrist cams are **`224×224`**, `observation.state` is **77-dim**, `action` is **20-dim** at 30 FPS.
   * **Data warning:** Never use legacy `Roco_ChamberTask/batch2/galbot.zip` (frozen `observation.state`). All our notebooks automatically filter any episode with `state.std() < 1e-4`.
3. **Why the Official Baseline (`ecm27_sim_track`) Plateaus:**
   * Trained **ResNet-18 from scratch** (`pretrained_backbone_weights: null`) on only **173 episodes** (`batch1`) at `224×224`.
   * Our 4 policy notebooks fix this via: (1) ImageNet-pretrained ResNet-34 @ native `480×640` on all 900 eps, (2) Diffusion Policy (`n_obs_steps=2`), (3) SmolVLA (pretrained VLM + Flow-Matching), and (4) Hierarchical 3-Expert + `StageRouterMLP`, plus inference-time **Stall/Deadlock Escape** in `src/policy_server.py`.

---

## 3. Colab Pro Troubleshooting Lessons Learned (Already Baked In)

* **Exact dependency pins (`lerobot==0.6.1`):** Must pin `"av>=15.0.0,<16.0.0"` (PyAV 16+ removes `av.option`) and `"packaging>=24.2,<26.0"`.
* **Colab pre-loaded `packaging` cache:** If Cell 2 upgrades `packaging` inside a running kernel, run `import os; os.kill(os.getpid(), 9)` once to force a fresh Python process (all `/content` files stay intact!), then skip Cell 2.
* **30 FPS timestamp rounding:** Always pass **`--tolerance_s=0.001 --num_workers=2`** to `lerobot-train` (exact setting from the official baseline README; default `0.0001` throws `FrameTimestampError`).
* **`torchao` warning:** Harmless on Colab — safe to ignore.
