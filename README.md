# RoboSG! 2027 - Chamber Service pi0.5

Team **ECM-087** (`jackalaka21`, `Hans-nn`, `ChengYeeYu`) entry for the **Singapore Embodied AI Challenge for Manufacturing** (ECM 2027 / RoboSG! 2027).

The project trains and evaluates policies for the chamber-service manipulation task, with a current focus on fine-tuning LeRobot `pi05` using subtask-aware training and running the resulting policy against the organisers' simulation.

## Current Repository State

The repository now includes work from three active areas:

- **Base repository:** ACT, Diffusion Policy, SmolVLA, and hierarchical-expert starting points with shared configuration and Docker support.
- **`chengyee/feat/data_labelling`:** data-state extraction, subtask boundary labelling, quality-control contact sheets, RunPod pi0.5 fine-tuning scripts, and a pi0.5 subtask LeRobot plugin.
- **`jack/feat/sim-video-recording`:** the local simulation workflow, policy container, submission-image tooling, and simulation diagnostics. This branch also extends the policy server and simulator scripts for evaluation and recording.

The feature branches may be supersets of `main` and should be reviewed before merging. Their README and code are available directly from each branch:

- [`chengyee/feat/data_labelling`](https://github.com/jackalaka21/sgeai-2027-ecm087/tree/chengyee/feat/data_labelling)
- [`jack/feat/sim-video-recording`](https://github.com/jackalaka21/sgeai-2027-ecm087/tree/jack/feat/sim-video-recording)

## Repository Layout

```text
.
├── README.md
├── Dockerfile
├── requirements.txt
├── .github/workflows/build-docker.yml
├── configs/
│   ├── deploy.yaml
│   └── experiments.yaml
├── docs/
│   ├── MASTER_PLAN.md
│   └── TEAM_WORKFLOW.md
├── notebooks/
│   ├── 00_download_to_gdrive.ipynb
│   ├── 01_train_act.ipynb
│   ├── 02_train_diffusion.ipynb
│   ├── 03_train_smolvla.ipynb
│   └── 04_train_hierarchical_experts.ipynb
├── scripts/
│   ├── download_data.py
│   └── split_stages.py
└── src/
    └── policy_server.py
```

The feature branches reorganise and extend this layout with `data_processing/`, `dataset/`, `lerobot_plugin/`, `sim/`, and `training/`. See the branch-specific READMEs and documentation for the complete, implementation-ready instructions.

## Policies

| Policy | Role |
| :--- | :--- |
| ACT | Colab training and offline submission fallback |
| Diffusion Policy | Multi-modal wiping and grasping policy |
| SmolVLA | Pretrained VLM and flow-matching policy |
| Hierarchical experts | Stage Router plus stage-specific expert policies |
| pi0.5 / `pi05_subtask` | Current subtask-aware policy direction on the feature branches |

## Data and Checkpoints

- Training demonstrations come from the `Roco_ChamberTask_LeRobot_v30` batches.
- Raw HDF5 state archives are used for subtask labelling; large datasets and model weights must not be committed to GitHub.
- Shared fine-tuned checkpoints are stored under [`sgeai-ecm087/ecm087-checkpoints`](https://huggingface.co/sgeai-ecm087/ecm087-checkpoints).
- Add Hugging Face credentials only as environment variables or repository/Colab secrets. Never commit a token.

## Baseline Workflow

1. Open a policy notebook in [`notebooks/`](notebooks/) and run it in Google Colab.
2. Upload the selected checkpoint to the shared Hugging Face checkpoint repository.
3. Configure the experiment and submission settings in [`configs/`](configs/).
4. Build and push the offline submission container with the GitHub Actions workflow.

The pi0.5, RunPod, simulator, and labelled-dataset workflows are documented on the feature branches and will become the main workflow after those branches are reviewed and merged.

## Competition Resources

- [Competition portal](https://nrp.gov.sg/SGEAIchallenge/)
- [Official simulation repository](https://github.com/rocochallenge/ecm2027_sim_track)
- [Hugging Face challenge organisation](https://huggingface.co/sgeaichallenge)
- [Team master plan](docs/MASTER_PLAN.md)
- [Team workflow](docs/TEAM_WORKFLOW.md)
- [Experiment tracker](configs/experiments.yaml)
