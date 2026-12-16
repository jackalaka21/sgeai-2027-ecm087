#!/usr/bin/env python3
"""Visual check of the subtask labels: one contact sheet per episode.

For each chosen episode, this downloads only the head-camera video from the LeRobot v3.0
copy, takes the frames 1 s before, at, and 1 s after each of the 6 boundaries in
dataset/labels/subtask_boundaries.csv, and saves a labelled 6x3 grid:

    qc/contact_sheets/<batch>__<episode>.jpg

How to check a sheet: in each row, the middle frame should be the moment named in
the row title (lid fully open, disk just out of the chamber, disk resting in the box, sponge
put down after wiping, new disk resting in the chamber, lid closed). The left frame should
still be the previous subtask and the right frame the next one.

Wipe faces: with --wipe, one sheet per episode with a row per face (floor / X- / Y- / X+ / Y+)
in the order the official scorer would credit them, frames 1 s before / at / after the credit
moment -> qc/wipe_sheets/. Check: in the middle frame, is the sponge on that face?

Usage:
    python data_processing/qc_contact_sheets.py --n 30                  # 30 random episodes
    python data_processing/qc_contact_sheets.py --episodes ChamberServiceTask_1792826713062718
    python data_processing/qc_contact_sheets.py --wipe --n 10 --flagged 10 --keep
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw

REPO = "sgeaichallenge/ecm2027_sim_data"
LEROBOT = "Roco_ChamberTask_LeRobot_v30"
HEAD = "videos/observation.images.first_person_camera_rgb/chunk-000/file-000.mp4"
BOUNDARIES = ["t_open", "t_removed", "t_boxed", "t_wiped", "t_installed", "t_closed"]
TITLES = ["1 lid open", "2 old disk out of chamber", "3 old disk resting in box",
          "4 sponge put down (wipe done)", "5 new disk resting in chamber", "6 lid closed"]
OFFSETS = [-30, 0, 30]  # frames (30 fps)
W, H = 320, 240         # thumbnail size
PAD_T = 22


def frame_count(video: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                          "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(video)],
                         capture_output=True, text=True, check=True).stdout
    return int(out.strip())


def grab(video: Path, idx: list[int]) -> dict[int, Image.Image]:
    """Decode the exact frame indices (in one pass) with ffmpeg's select filter."""
    uniq = sorted(set(idx))
    sel = "+".join(f"eq(n\\,{i})" for i in uniq)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf",
                          f"select='{sel}',scale={W}:{H}", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    arr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    if len(arr) != len(uniq):
        raise RuntimeError(f"got {len(arr)} frames, wanted {len(uniq)}")
    return {i: Image.fromarray(a) for i, a in zip(uniq, arr)}


def sheet(row: pd.Series, video: Path, out: Path, n_video: int) -> None:
    T = int(row["T"])
    idx = [min(max(int(row[b]) + o, 0), min(T, n_video) - 1) for b in BOUNDARIES for o in OFFSETS]
    frames = grab(video, idx)
    canvas = Image.new("RGB", (W * 3, (H + PAD_T) * 6 + 30), "white")
    d = ImageDraw.Draw(canvas)
    d.text((5, 8), f"{row['batch']}/{row['episode']}  T={T} (video {n_video})  "
                   f"valid={row['valid']} {row['flags'] if isinstance(row['flags'], str) else ''}", fill="black")
    for r, (b, title) in enumerate(zip(BOUNDARIES, TITLES)):
        y = 30 + r * (H + PAD_T)
        for c, o in enumerate(OFFSETS):
            t = idx[r * 3 + c]
            canvas.paste(frames[t], (c * W, y + PAD_T))
            label = f"{title}" if o == 0 else ("before -1s" if o < 0 else "after +1s")
            d.text((c * W + 5, y + 5), f"{label}  [frame {t}]", fill="red" if o == 0 else "gray")
    canvas.save(out, quality=85)


def wipe_sheet(row: pd.Series, video: Path, out: Path, n_video: int) -> None:
    """One row per wipe face, in the order the scorer would credit them:
    frames 1 s before / at / 1 s after the credit moment (0.5 s of continuous contact)."""
    credits = json.loads(row["wipe_credits"]) if isinstance(row.get("wipe_credits"), str) else {}
    if not credits:
        return
    faces = sorted(credits, key=credits.get)
    last = min(int(row["T"]), n_video) - 1
    idx = [min(max(credits[f] + o, 0), last) for f in faces for o in OFFSETS]
    frames = grab(video, idx)
    canvas = Image.new("RGB", (W * 3, (H + PAD_T) * len(faces) + 30), "white")
    d = ImageDraw.Draw(canvas)
    fl = row.get("wipe_flags")
    d.text((5, 8), f"WIPE {row['episode']}  credit order={'>'.join(faces)}  "
                   f"{fl if isinstance(fl, str) else ''}", fill="black")
    names = {"floor": "floor", "X-": "X- wall", "X+": "X+ wall", "Y-": "Y- wall", "Y+": "Y+ wall"}
    for r, f in enumerate(faces):
        y = 30 + r * (H + PAD_T)
        for c, o in enumerate(OFFSETS):
            t = idx[r * 3 + c]
            canvas.paste(frames[t], (c * W, y + PAD_T))
            label = f"{r + 1}. {names[f]} CREDITED" if o == 0 else ("before -1s" if o < 0 else "after +1s")
            d.text((c * W + 5, y + 5), f"{label}  [frame {t}]", fill="red" if o == 0 else "gray")
    canvas.save(out, quality=85)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=Path("dataset/labels/subtask_boundaries.csv"))
    ap.add_argument("--out", type=Path, default=Path("qc/contact_sheets"))
    ap.add_argument("--videos", type=Path, default=Path("qc/_videos"), help="video cache (deleted unless --keep)")
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", nargs="*", help="specific episode names (overrides --n)")
    ap.add_argument("--keep", action="store_true", help="keep the downloaded videos")
    ap.add_argument("--wipe", action="store_true",
                    help="make wipe-region sheets (qc/wipe_sheets) instead of boundary sheets")
    ap.add_argument("--flagged", type=int, default=0,
                    help="with --wipe: also add this many episodes that have wipe_flags")
    args = ap.parse_args()

    df = pd.read_csv(args.labels)
    if args.episodes:
        pick = df[df.episode.isin(args.episodes)]
    else:
        pick = df.loc[random.Random(args.seed).sample(list(df.index), min(args.n, len(df)))]
    if args.wipe:
        if args.flagged:
            fl = df[df.wipe_flags.fillna("") != ""]
            pick = pd.concat([pick, fl.loc[random.Random(args.seed + 1).sample(
                list(fl.index), min(args.flagged, len(fl)))]]).drop_duplicates("episode")
        if args.out == Path("qc/contact_sheets"):
            args.out = Path("qc/wipe_sheets")
    args.out.mkdir(parents=True, exist_ok=True)
    mismatches = []
    for k, (_, row) in enumerate(pick.iterrows(), 1):
        out = args.out / f"{row['batch']}__{row['episode']}.jpg"
        if out.exists():
            print(f"[{k}/{len(pick)}] skip {out.name}")
            continue
        if row[BOUNDARIES].isna().any():
            print(f"[{k}/{len(pick)}] no boundaries, skip {row['episode']}")
            continue
        path = f"{LEROBOT}/{row['batch']}/{row['episode']}/{HEAD}"
        video = Path(hf_hub_download(REPO, path, repo_type="dataset", local_dir=args.videos))
        n_video = frame_count(video)
        if abs(n_video - int(row["T"])) > 1:
            mismatches.append((row["episode"], int(row["T"]), n_video))
        (wipe_sheet if args.wipe else sheet)(row, video, out, n_video)
        if not args.keep:
            video.unlink()
        print(f"[{k}/{len(pick)}] {out}  (T={row['T']}, video frames={n_video})", flush=True)
    if mismatches:
        print("FRAME COUNT MISMATCH (labels T vs video):", mismatches)


if __name__ == "__main__":
    main()
