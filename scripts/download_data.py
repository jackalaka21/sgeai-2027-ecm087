"""
Download selective subsets of the ECM 2027 dataset and baseline checkpoints
directly from Hugging Face Hub (for use on a cloud GPU VM / neocloud or Colab).
"""

import argparse
from pathlib import Path
from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description="Download ECM 2027 assets from Hugging Face")
    parser.add_argument(
        "--dest",
        type=str,
        default="data",
        help="Destination directory (e.g. 'data' or '/content/drive/MyDrive/sgeai-2027-ecm087/data')",
    )
    parser.add_argument(
        "--mode",
        choices=["starter", "lerobot_batch1", "lerobot_all", "raw_batch1"],
        default="starter",
        help=(
            "starter: docker files + ACT baseline checkpoint only (~few GB); "
            "lerobot_batch1: LeRobot v3.0 batch1; "
            "lerobot_all: LeRobot v3.0 batches 1-4; "
            "raw_batch1: Raw HDF5 batch1 (~490 GB - needs large disk!)"
        ),
    )
    args = parser.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    # Always grab official docker reference + baseline checkpoint in starter mode
    if args.mode == "starter":
        print("Downloading official docker/chamber_service reference...")
        snapshot_download(
            repo_id="sgeaichallenge/ecm2027_sim_data",
            repo_type="dataset",
            allow_patterns=["docker/*", "README.md"],
            local_dir=dest / "ecm2027_sim_data",
        )
        print("Downloading official ACT baseline checkpoints (ecm27_sim_track)...")
        snapshot_download(
            repo_id="sgeaichallenge/ecm27_sim_track",
            repo_type="model",
            local_dir=dest / "checkpoints" / "ecm27_sim_track",
        )
    elif args.mode == "lerobot_batch1":
        print("Downloading LeRobot v3.0 batch1...")
        snapshot_download(
            repo_id="sgeaichallenge/ecm2027_sim_data",
            repo_type="dataset",
            allow_patterns=["Roco_ChamberTask_LeRobot_v30/batch1/*"],
            local_dir=dest / "ecm2027_sim_data",
        )
    elif args.mode == "lerobot_all":
        print("Downloading LeRobot v3.0 batches 1-4...")
        snapshot_download(
            repo_id="sgeaichallenge/ecm2027_sim_data",
            repo_type="dataset",
            allow_patterns=["Roco_ChamberTask_LeRobot_v30/*"],
            local_dir=dest / "ecm2027_sim_data",
        )
    elif args.mode == "raw_batch1":
        print("WARNING: Raw HDF5 batch1 is ~490 GB!")
        snapshot_download(
            repo_id="sgeaichallenge/ecm2027_sim_data",
            repo_type="dataset",
            allow_patterns=["Roco_ChamberTask/batch1/*"],
            local_dir=dest / "ecm2027_sim_data",
        )

    print("Done! Files saved under:", dest.resolve())


if __name__ == "__main__":
    main()
