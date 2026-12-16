#!/usr/bin/env python3
"""Build the merged pi0.5 training dataset from the LeRobot v3.0 episode folders.

Steps
  1. download   Roco_ChamberTask_LeRobot_v30/<batch>/ChamberServiceTask_*  (skip with --no-download)
  2. filter     drop episodes whose observation.state never changes (frozen-state copies)
  3. merge      lerobot.datasets.aggregate.aggregate_datasets  (one dataset, videos concatenated)
  4. state      observation.state 77 -> 16 dims IN PLACE (data parquet, info.json, per-episode
                stats): left arm 7, right arm 7, left gripper, right gripper. The rest are wrapping
                omni-wheel rollers, wheel angles, mirrored finger joints and constant torso/head joints.
  4b. actions   remove quaternion sign flips in the arm poses (same rotations; see
                canonicalize_action_quats)
  5. stats      recompute meta/stats.json (incl. q01/q99 quantiles, which pi05 normalises with)
  6. bookkeeping
                meta/ecm087_episodes.csv  episode_index -> batch / original episode name
                meta/ecm087_split.json    train / holdout episode indices (holdout = --holdout fraction)

Train on the train split with:  --dataset.episodes="$(jq -c .train <root>/meta/ecm087_split.json)"

Usage (RunPod, ~100-120 GB of videos):
    python training/pi05_finetune/prepare_pi05_dataset.py --raw /workspace/raw --out /workspace/ecm087_pi05
Quick local test:
    python training/pi05_finetune/prepare_pi05_dataset.py --batches batch1 --limit 3 --raw /tmp/raw --out /tmp/merged
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download

REPO = "sgeaichallenge/ecm2027_sim_data"
LEROBOT = "Roco_ChamberTask_LeRobot_v30"
STATE = "observation.state"

# Indices into the 77-dim joint-position state (from the HDF5 action_space_definition).
LEFT_ARM = [50, 53, 55, 57, 59, 61, 63]
RIGHT_ARM = [51, 54, 56, 58, 60, 62, 64]
GRIPPERS = [65, 69]
STATE_IDX = LEFT_ARM + RIGHT_ARM + GRIPPERS
STATE_NAMES = ([f"left_arm_joint{i}" for i in range(1, 8)] + [f"right_arm_joint{i}" for i in range(1, 8)]
               + ["left_gripper_joint", "right_gripper_joint"])


def episode_dirs_on_hub(batches: list[str], limit: int | None) -> dict[str, list[str]]:
    api = HfApi()
    out = {}
    for b in batches:
        eps = sorted(f.path.split("/")[-1] for f in api.list_repo_tree(
            REPO, repo_type="dataset", path_in_repo=f"{LEROBOT}/{b}")
            if f.path.split("/")[-1].startswith("ChamberServiceTask_"))
        out[b] = eps[:limit] if limit else eps
    return out


def download(raw: Path, wanted: dict[str, list[str]], workers: int) -> None:
    patterns = [f"{LEROBOT}/{b}/{e}/*" for b, eps in wanted.items() for e in eps]
    snapshot_download(REPO, repo_type="dataset", allow_patterns=patterns,
                      local_dir=raw, max_workers=workers)


def is_frozen(ep_dir: Path) -> bool:
    parquets = sorted(ep_dir.glob("data/**/*.parquet"))
    if not parquets:
        return True
    s = np.stack(pq.read_table(parquets[0], columns=[STATE])[STATE].to_pylist())
    return float(s.std(axis=0).max()) < 1e-4


def subset_vec(v, n_full: int):
    """Subset a per-dim stats vector (length n_full) to STATE_IDX; leave anything else alone."""
    a = np.asarray(v)
    if a.ndim >= 1 and a.shape[0] == n_full:
        return a[STATE_IDX]
    return v


def apply_state_subset(root: Path) -> None:
    info_p = root / "meta" / "info.json"
    info = json.loads(info_p.read_text())
    n_full = info["features"][STATE]["shape"][0]
    if n_full == len(STATE_IDX):
        print("state already subset, skipping")
        return
    assert n_full == 77, f"expected 77-dim state, got {n_full}"

    for p in sorted((root / "data").glob("*/*.parquet")):
        df = pd.read_parquet(p)
        df[STATE] = [np.asarray(s, dtype=np.float32)[STATE_IDX] for s in df[STATE]]
        df.to_parquet(p, index=False)

    for p in sorted((root / "meta" / "episodes").glob("*/*.parquet")):
        df = pd.read_parquet(p)
        for c in [c for c in df.columns if c.startswith(f"stats/{STATE}/")]:
            df[c] = [subset_vec(v, n_full) for v in df[c]]
        df.to_parquet(p, index=False)

    info["features"][STATE]["shape"] = [len(STATE_IDX)]
    info["features"][STATE]["names"] = STATE_NAMES
    info_p.write_text(json.dumps(info, indent=4))


QUAT_SLICES = (slice(3, 7), slice(10, 14))   # wxyz of left / right arm_link7 pose in the action


def canonicalize_action_quats(root: Path) -> None:
    """Remove quaternion sign flips (q and -q are the same rotation) from the action column.

    The recorded actions flip sign often (99% of episodes, up to 85 times each), which looks
    like a large jump to the model. Per arm: the first frame of each episode takes the sign
    closest to the dataset's average orientation (Markley average), then the sign is kept
    continuous frame to frame. Rotations are unchanged, and the sim's IK accepts either sign.
    The references are written to meta/ecm087_quat_ref.json.
    """
    files = sorted((root / "data").glob("*/*.parquet"))
    dfs = {p: pd.read_parquet(p) for p in files}
    allq = np.concatenate([np.stack(df["action"].values) for df in dfs.values()])
    refs = []
    for sl in QUAT_SLICES:
        q = allq[:, sl] / np.linalg.norm(allq[:, sl], axis=1, keepdims=True)
        refs.append(np.linalg.eigh(q.T @ q)[1][:, -1])
    flips_before = flips_after = 0
    for p, df in dfs.items():
        df = df.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)
        act = np.stack(df["action"].values).astype(np.float32)
        for ep in df["episode_index"].unique():
            rows = np.nonzero(df["episode_index"].values == ep)[0]
            for sl, ref in zip(QUAT_SLICES, refs):
                q = act[rows, sl]
                flips_before += int(((q[1:] * q[:-1]).sum(1) < 0).sum())
                sign = np.ones(len(q), dtype=np.float32)
                sign[0] = 1.0 if q[0] @ ref >= 0 else -1.0
                for t in range(1, len(q)):
                    sign[t] = sign[t - 1] * (1.0 if q[t] @ q[t - 1] >= 0 else -1.0)
                q = q * sign[:, None]
                flips_after += int(((q[1:] * q[:-1]).sum(1) < 0).sum())
                act[rows, sl] = q
        df["action"] = list(act)
        df.to_parquet(p, index=False)
    (root / "meta" / "ecm087_quat_ref.json").write_text(json.dumps(
        {"left_wxyz": refs[0].tolist(), "right_wxyz": refs[1].tolist()}))
    print(f"quaternion sign flips in actions: {flips_before} -> {flips_after}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batches", nargs="+", default=["batch1", "batch2", "batch3", "batch4"])
    ap.add_argument("--raw", type=Path, required=True, help="where the per-episode LeRobot folders go")
    ap.add_argument("--out", type=Path, required=True, help="merged dataset root (overwritten)")
    ap.add_argument("--repo-id", default="local/ecm087_pi05")
    ap.add_argument("--limit", type=int, default=None, help="episodes per batch (testing)")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--workers", type=int, default=16, help="download threads")
    ap.add_argument("--holdout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.datasets.dataset_tools import recompute_stats
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    wanted = episode_dirs_on_hub(args.batches, args.limit)
    print({b: len(e) for b, e in wanted.items()})
    if not args.no_download:
        download(args.raw, wanted, args.workers)

    # 2. filter
    keep, rejected = [], []
    for b, eps in wanted.items():
        for e in eps:
            d = args.raw / LEROBOT / b / e
            (rejected if is_frozen(d) else keep).append((b, e, d))
    print(f"keeping {len(keep)} episodes, rejected {len(rejected)}: {[f'{b}/{e}' for b, e, _ in rejected][:10]}")

    # 3. merge (episode_index follows the order of `keep`)
    if args.out.exists():
        shutil.rmtree(args.out)
    # one mp4 per episode: batch2 is encoded differently (High 4:4:4, no B-frames, ~8x bitrate) from
    # batch1/3/4, and LeRobot's stream-copy concatenation crashes when it joins the two kinds
    aggregate_datasets(repo_ids=[f"local/{b}_{e}" for b, e, _ in keep], aggr_repo_id=args.repo_id,
                       roots=[d for _, _, d in keep], aggr_root=args.out, concatenate_videos=False)

    # 4. state subset, 5. stats
    apply_state_subset(args.out)
    canonicalize_action_quats(args.out)
    ds = LeRobotDataset(args.repo_id, root=args.out)
    recompute_stats(ds)

    # 6. bookkeeping
    with open(args.out / "meta" / "ecm087_episodes.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["episode_index", "batch", "episode"])
        for i, (b, e, _) in enumerate(keep):
            w.writerow([i, b, e])
    idx = list(range(len(keep)))
    random.Random(args.seed).shuffle(idx)
    n_hold = max(1, round(args.holdout * len(idx))) if len(idx) > 1 else 0
    split = {"holdout": sorted(idx[:n_hold]), "train": sorted(idx[n_hold:])}
    (args.out / "meta" / "ecm087_split.json").write_text(json.dumps(split))

    # summary / sanity
    ds = LeRobotDataset(args.repo_id, root=args.out)
    st = ds.meta.stats[STATE]
    print(f"\nmerged: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames, "
          f"{ds.meta.total_tasks} task(s), fps {ds.fps}")
    print(f"state shape {ds.meta.features[STATE]['shape']}, stats keys {sorted(st)}")
    print("state q01", np.round(st["q01"], 3), "\nstate q99", np.round(st["q99"], 3))
    a = ds.meta.stats["action"]
    print("action q01", np.round(a["q01"], 3), "\naction q99", np.round(a["q99"], 3))
    print(f"split: {len(split['train'])} train / {len(split['holdout'])} holdout -> meta/ecm087_split.json")


if __name__ == "__main__":
    main()
