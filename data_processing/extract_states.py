#!/usr/bin/env python3
"""Extract the small ground-truth state arrays from the raw RoboSG! chamber archives.

Each raw archive `Roco_ChamberTask/<batch>/ChamberServiceTask_<id>.tar.gz` (up to ~19 GB)
holds `galbot_success.hdf5` plus a `galbot.zip` we never need. This script streams each
archive from Hugging Face without saving it, writes only the HDF5 to a temp file,
keeps the arrays needed for subtask labelling (a few MB) and deletes the temp file.

Output (one file per episode, name matches the LeRobot v3.0 episode folder):
    <out>/<batch>/ChamberServiceTask_<id>.npz
    <out>/manifest.jsonl        one JSON line per attempt (ok / error)

Resumable: episodes whose .npz already exists are skipped.

Usage:
    python data_processing/extract_states.py --batches batch2 --limit 5      # quick test
    python data_processing/extract_states.py --batches batch1 batch2 batch3 batch4 --workers 3
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import tempfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
from huggingface_hub import HfApi, HfFileSystem

REPO = "sgeaichallenge/ecm2027_sim_data"
RAW_PREFIX = "Roco_ChamberTask"
HDF5_NAME = "galbot_success.hdf5"
CHUNK = 8 * 1024 * 1024

# Per-demo datasets to keep (paths relative to data/demo_N). Everything under
# states/ is kept except the robot joint velocities, which labelling doesn't need.
KEEP_OBS = ["actions", "obs/eef_pos", "obs/eef_quat", "obs/gripper_pos"]
SKIP_STATES = {"states/articulation/robot/joint_velocity"}
ENV_ARG_KEYS = ["lang", "success_stages", "scene_name", "robot_name",
                "init_robot_base_pos", "init_robot_base_ori", "env_name"]

_manifest_lock = threading.Lock()


def list_archives(api: HfApi, batch: str) -> list[tuple[str, int]]:
    items = api.list_repo_tree(REPO, repo_type="dataset", path_in_repo=f"{RAW_PREFIX}/{batch}")
    out = [(f.path, f.size) for f in items
           if getattr(f, "size", None) is not None and f.path.endswith(".tar.gz")]
    return sorted(out)


def is_safe_member(m: tarfile.TarInfo) -> bool:
    name = m.name
    return (m.isfile() and not name.startswith("/") and ".." not in name.split("/")
            and name.split("/")[-1] == HDF5_NAME)


def stream_hdf5_to(fs: HfFileSystem, repo_path: str, dst: Path) -> int:
    """Stream the tar.gz and copy only the HDF5 member to dst. Returns bytes written."""
    with fs.open(f"datasets/{REPO}/{repo_path}", "rb", block_size=0) as fh, \
            tarfile.open(fileobj=fh, mode="r|gz") as tar:
        for m in tar:
            if not is_safe_member(m):
                continue  # non-matching members are skipped as the stream advances
            src = tar.extractfile(m)
            n = 0
            with open(dst, "wb") as out:
                while chunk := src.read(CHUNK):
                    out.write(chunk)
                    n += len(chunk)
            if n != m.size:
                raise IOError(f"short read: {n} of {m.size} bytes")
            return n
    raise FileNotFoundError(f"{HDF5_NAME} not found in archive")


def extract_arrays(h5_path: Path) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    meta: dict = {}
    with h5py.File(h5_path, "r") as f:
        data = f["data"]
        env_args = json.loads(data.attrs.get("env_args", "{}"))
        meta["env_args"] = {k: env_args.get(k) for k in ENV_ARG_KEYS}
        meta["demos"] = {}
        for demo in sorted(data.keys()):
            g = data[demo]
            meta["demos"][demo] = {k: (v.item() if hasattr(v, "item") else v)
                                   for k, v in g.attrs.items()}

            def keep(name: str, obj, demo=demo):
                if isinstance(obj, h5py.Dataset) and f"states/{name}" not in SKIP_STATES:
                    arrays[f"{demo}/states/{name}"] = obj[()]

            if "states" in g:
                g["states"].visititems(keep)
            for k in KEEP_OBS:
                if k in g:
                    arrays[f"{demo}/{k}"] = g[k][()]
    arrays["meta"] = np.array(json.dumps(meta, default=str))
    return arrays


def log(out_dir: Path, rec: dict) -> None:
    with _manifest_lock, open(out_dir / "manifest.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def process(fs, repo_path, size, batch, out_dir, tmp_root, retries) -> str:
    ep = Path(repo_path).name.removesuffix(".tar.gz")
    dst = out_dir / batch / f"{ep}.npz"
    if dst.exists():
        return f"skip {batch}/{ep}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        tmpdir = Path(tempfile.mkdtemp(prefix=f"{ep}_", dir=tmp_root))
        t0 = time.time()
        try:
            h5_bytes = stream_hdf5_to(fs, repo_path, tmpdir / HDF5_NAME)
            arrays = extract_arrays(tmpdir / HDF5_NAME)
            part = dst.with_suffix(".part.npz")
            np.savez_compressed(part, **arrays)
            os.replace(part, dst)
            lens = {k.split("/")[0]: int(v.shape[0]) for k, v in arrays.items()
                    if k.endswith("/actions")}
            log(out_dir, {"batch": batch, "episode": ep, "status": "ok",
                          "archive_bytes": size, "hdf5_bytes": h5_bytes, "lengths": lens,
                          "npz_bytes": dst.stat().st_size, "seconds": round(time.time() - t0, 1)})
            return f"ok   {batch}/{ep} {lens} {time.time() - t0:.0f}s"
        except Exception as e:  # noqa: BLE001 - log and retry any failure
            err = f"{type(e).__name__}: {e}"
            log(out_dir, {"batch": batch, "episode": ep, "status": "error",
                          "attempt": attempt, "error": err,
                          "trace": traceback.format_exc(limit=3)})
            if attempt == retries:
                return f"FAIL {batch}/{ep} {err}"
            time.sleep(10 * attempt)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    return f"FAIL {batch}/{ep}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batches", nargs="+", default=["batch1", "batch2", "batch3", "batch4"])
    ap.add_argument("--out", type=Path, default=Path("dataset/dataset_states"),
                    help="output dir (keep it out of git; default ./dataset/dataset_states)")
    ap.add_argument("--tmp", type=Path, default=None,
                    help="scratch dir for the temporary HDF5 (default <out>/_tmp)")
    ap.add_argument("--workers", type=int, default=2, help="archives streamed in parallel")
    ap.add_argument("--limit", type=int, default=None, help="max archives per batch (testing)")
    ap.add_argument("--smallest-first", action="store_true", help="process small archives first")
    ap.add_argument("--retries", type=int, default=3)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    tmp_root = args.tmp or args.out / "_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)

    api, fs = HfApi(), HfFileSystem()
    jobs = []
    for b in args.batches:
        arch = list_archives(api, b)
        if args.smallest_first:
            arch.sort(key=lambda x: x[1])
        if args.limit:
            arch = arch[: args.limit]
        print(f"{b}: {len(arch)} archives, {sum(s for _, s in arch) / 1e9:.1f} GB to stream", flush=True)
        jobs += [(p, s, b) for p, s in arch]

    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process, fs, p, s, b, args.out, tmp_root, args.retries) for p, s, b in jobs]
        for fut in as_completed(futs):
            done += 1
            print(f"[{done}/{len(jobs)}] {fut.result()}", flush=True)


if __name__ == "__main__":
    main()
