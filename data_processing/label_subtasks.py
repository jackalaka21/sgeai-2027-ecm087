#!/usr/bin/env python3
"""Rule-based subtask boundaries from the simulator's ground-truth object states.

Input : <states>/<batch>/<episode>.npz   (from data_processing/extract_states.py)
Output: dataset/labels/subtask_boundaries.csv    (one row per episode, committed to git)
        Frame indices are LeRobot v3.0 frame indices (see to_lerobot_frames) unless --hdf5-frames.

Objects are found by role, not hard-coded positions:
  lid       = articulation Chamber001_01, joint 0 (0 = closed, about -1.3..-1.6 rad open)
  old disk  = the rigid object (other than the sponge/table) that starts inside the chamber
  new disk  = the other disk, which ends inside the chamber
  sponge    = spongebody

Boundaries (frame index where the subtask ENDS, i.e. the next one starts):
  t_open       lid first reaches min(OPEN_FRAC x max opening, OPEN_CAP)
  t_removed    old disk first leaves the chamber footprint (xy distance > OUT_R)
  t_boxed      old disk first at rest (still for 1 s) far from the chamber
  t_wiped      sponge put down for the last time (stays within REST_TOL of its final position)
  t_installed  new disk seated, gripper released and hand pulled >5 cm away (see installed_time)
  t_closed     lid stays below CLOSED_FRAC of max opening until the end
Extra (not a boundary): t_sponge_pick = sponge first moves after t_boxed.
Wipe faces (inside subtask 4, t_boxed..t_wiped): floor / X- / Y- / X+ / Y+ with the OFFICIAL
scorer's geometry (see wipe_regions); `wipe_credits` = frame each face would be credited
(0.5 s continuous contact), `wipe_credit_order` = their order; `wipe_segments` = JSON [[region, start, end), ...] covering
the whole wipe subtask (travel time is assigned to the region being moved to).

Per-frame subtask index s(t) in 0..5:  boundaries b1..b6 -> s = number of b_i <= t (capped at 5).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download

REPO = "sgeaichallenge/ecm2027_sim_data"
LEROBOT = "Roco_ChamberTask_LeRobot_v30"

SUBTASKS = [
    "Lift off the chamber top",
    "Extract the large part from the chamber",
    "Pack the part into the box",
    "Wipe the chamber",
    "Unbox the replacement part and place it in the chamber",
    "Close up the chamber",
]
BOUNDARIES = ["t_open", "t_removed", "t_boxed", "t_wiped", "t_installed", "t_closed"]

OPEN_FRAC = 0.85     # lid "open" once it reaches this fraction of its max opening
CLOSED_FRAC = 0.10   # lid "closed" below this fraction
IN_R = 0.05          # m, xy distance to chamber centre that counts as "in the chamber"
OUT_R = 0.25         # m, xy distance that counts as "out of the chamber"
REST_TOL = 0.03      # m, object considered settled within this of its final position
MOVE_TOL = 0.03      # m, object considered moved beyond this from its start
OPEN_CAP = 1.0      # rad, an opening this large always counts as open
STILL_N = 30        # frames (1 s) an object must stay within STILL_TOL to count as at rest
STILL_TOL = 0.01    # m
SEAT_TOL = 0.01     # m, new disk counts as seated within this of its final position
GRIP_CLOSED = 0.3   # rad, gripper_pos above this = closed on something
GRIP_OPEN = 0.1     # rad, below this = open
AWAY_M = 0.05       # m, hand must move this much further from the disk after releasing
FAR_R = 0.60
# Wipe faces: geometry copied from the official scorer (robofinals_tasks/chamber_service_task.py,
# ecm2027_sim_track @ 1fd0e3ea9), relative to the original disk's resting position.
WIPE_REGIONS = ["floor", "X-", "Y-", "X+", "Y+"]
SCORER_TO_REGION = np.array([1, 3, 2, 4, 0])   # scorer face order x_neg,x_pos,y_neg,y_pos,floor -> WIPE_REGIONS
CHAMBER_INNER_HALF_X = 0.344
CHAMBER_INNER_HALF_Y = 0.347
CHAMBER_FLOOR_BELOW_PART_M = 0.183
CHAMBER_INNER_HEIGHT_M = 0.30
WIPE_FACE_MAX_DISTANCE_M = 0.08
WIPE_FACE_OUTSIDE_TOLERANCE_M = 0.01
SPONGE_CONTACT_FRAMES = 15   # 0.5 s at 30 fps (scorer: SPONGE_CHAMBER_CONTACT_DURATION_S)
REF_FRAME = 15               # scorer latches the original disk pose 0.5 s after reset
MIN_RUN = 60        # frames (2 s); shorter runs of a region are ignored
MOVE_WIN = 15       # frames each side; sponge must move > MOVE_MIN within this window to count as wiping
MOVE_MIN = 0.01     # m         # m, old disk must end at least this far from the chamber (in the box)


def settled_from(pos: np.ndarray, tol: float) -> int:
    """First frame from which pos stays within tol of its final value."""
    d = np.linalg.norm(pos - pos[-1], axis=1)
    away = np.nonzero(d > tol)[0]
    return int(away[-1] + 1) if len(away) else 0


def first_still(pos: np.ndarray, where: np.ndarray, start: int = 0) -> int | None:
    """First frame >= start where `where` holds and pos moves < STILL_TOL over the next STILL_N frames."""
    T = len(pos)
    for t in range(start, T - STILL_N):
        if where[t] and np.linalg.norm(pos[t:t + STILL_N] - pos[t], axis=1).max() < STILL_TOL:
            return t
    return None


def installed_time(z, demo: str, disk: np.ndarray, opening: np.ndarray, start: int) -> int:
    """End of "install": new disk seated AND gripper released AND hand pulled away.

    The disk often stops moving while the gripper is still holding or pressing it
    (and demos re-grasp to adjust), so "disk at rest" alone ends this subtask too early.
    """
    seated = settled_from(disk, SEAT_TOL)
    grip = z[f"{demo}/obs/gripper_pos"].max(axis=1)          # >0 = closed
    eef = z[f"{demo}/obs/eef_pos"]                            # (T, 2 hands, xyz), world frame
    # lid-closing starts after the last frame the lid is still mostly open
    after = np.nonzero(opening[start:] >= 0.8 * opening[start:].max())[0]
    lid_close = start + int(after[-1]) if len(after) else len(grip)
    rel = np.nonzero((grip[start:lid_close - 1] > GRIP_CLOSED) & (grip[start + 1:lid_close] <= GRIP_OPEN))[0]
    t_rel = start + int(rel[-1]) + 1 if len(rel) else seated
    t0 = max(seated, t_rel)
    hand = int(np.argmin(np.linalg.norm(eef[t_rel] - disk[t_rel], axis=1)))
    dist = np.linalg.norm(eef[:, hand] - disk, axis=1)
    away = first(dist > dist[t_rel] + AWAY_M, t0)
    return away if away is not None and away < lid_close else t0


def wipe_regions(rel: np.ndarray, quat: np.ndarray | None = None) -> np.ndarray:
    """Per-frame wipe face index (0..4 = WIPE_REGIONS, -1 = not wiping), as the official scorer does.

    rel = sponge centre relative to the ORIGINAL disk's resting position (= cavity centre).
    Mirrors ChamberServiceTask._update_wipe_faces (ecm2027_sim_track, 1fd0e3ea9): the face is
    the nearest cavity face to the sponge centre; the centre must be inside the cavity and
    within WIPE_FACE_MAX_DISTANCE_M of it. The scorer also needs sponge-chamber contact, which
    the data doesn't record; "sponge moving" stands in for it.
    """
    h = rel[:, 2] + CHAMBER_FLOOR_BELOW_PART_M
    # scorer order: x_neg, x_pos, y_neg, y_pos, floor
    dist = np.stack([rel[:, 0] + CHAMBER_INNER_HALF_X, CHAMBER_INNER_HALF_X - rel[:, 0],
                     rel[:, 1] + CHAMBER_INNER_HALF_Y, CHAMBER_INNER_HALF_Y - rel[:, 1], h], 1)
    nd, nf = dist.min(1), dist.argmin(1)
    touching = (nd >= -WIPE_FACE_OUTSIDE_TOLERANCE_M) & (h <= CHAMBER_INNER_HEIGHT_M) & (nd <= WIPE_FACE_MAX_DISTANCE_M)
    pad = np.pad(rel, ((MOVE_WIN, MOVE_WIN), (0, 0)), mode="edge")
    moving = np.linalg.norm(pad[2 * MOVE_WIN:] - pad[:-2 * MOVE_WIN], axis=1) > MOVE_MIN
    return np.where(touching & moving, SCORER_TO_REGION[nf], -1)


def wipe_credits(lab: np.ndarray, t0: int) -> dict[str, int]:
    """Frame at which the scorer would credit each face: SPONGE_CONTACT_FRAMES of continuous contact."""
    out: dict[str, int] = {}
    for r, name in enumerate(WIPE_REGIONS):
        run = 0
        for t, v in enumerate(lab):
            run = run + 1 if v == r else 0
            if run >= SPONGE_CONTACT_FRAMES:
                out[name] = t + t0
                break
    return out


def wipe_segments(lab: np.ndarray, t0: int) -> list[tuple[str, int, int]]:
    """Contiguous wipe-region segments [(region, start, end)], frames offset by t0.

    Runs shorter than MIN_RUN are dropped; gaps (sponge outside / ambiguous) go to the
    NEXT region (the robot is moving there), the tail after the last region to the last one.
    """
    runs, i = [], 0
    while i < len(lab):
        j = i
        while j < len(lab) and lab[j] == lab[i]:
            j += 1
        if lab[i] >= 0 and j - i >= MIN_RUN:
            if runs and runs[-1][0] == lab[i]:
                runs[-1][2] = j
            else:
                runs.append([int(lab[i]), i, j])
        i = j
    if not runs:
        return []
    runs[0][1] = 0
    for a, b in zip(runs, runs[1:]):
        a[2] = b[1]                      # gap -> next region starts right after previous ends
    runs[-1][2] = len(lab)
    return [(WIPE_REGIONS[r], s + t0, e + t0) for r, s, e in runs]


def first(mask: np.ndarray, start: int = 0) -> int | None:
    idx = np.nonzero(mask[start:])[0]
    return int(idx[0] + start) if len(idx) else None


def label_episode(z, demo: str = "demo_0") -> dict:
    g = lambda k: z[f"{demo}/states/{k}"]
    rigid = sorted({k.split("/")[3] for k in z.files
                    if k.startswith(f"{demo}/states/rigid_object/") and k.endswith("root_pose")})
    lid = g("articulation/Chamber001_01/joint_position")[:, 0]
    ch = g("articulation/Chamber001_01/root_pose")[0, :2]
    T = len(lid)
    pos = {n: g(f"rigid_object/{n}/root_pose")[:, :3] for n in rigid}
    dxy = {n: np.linalg.norm(p[:, :2] - ch, axis=1) for n, p in pos.items()}

    flags: list[str] = []
    cands = [n for n in rigid if n not in ("spongebody",) and not n.startswith("Table")]
    old = min(cands, key=lambda n: dxy[n][0])
    new = min((n for n in cands if n != old), key=lambda n: dxy[n][-1], default=None)
    sponge = "spongebody" if "spongebody" in pos else None
    if dxy[old][0] > IN_R:
        flags.append("old_not_in_chamber_at_start")
    if new is None or dxy[new][-1] > IN_R:
        flags.append("new_not_in_chamber_at_end")
    if dxy[old][-1] < FAR_R:
        flags.append("old_not_far_at_end")
    if sponge is None:
        flags.append("no_sponge")

    opening = -lid                               # positive = open
    omax = float(opening.max())
    b: dict[str, int | None] = dict.fromkeys(BOUNDARIES)
    # capped so a lid pushed wider later doesn't delay "open"
    b["t_open"] = first(opening >= min(OPEN_FRAC * omax, OPEN_CAP))
    b["t_removed"] = first(dxy[old] > OUT_R, b["t_open"] or 0)
    # first time the old disk is far from the chamber and still for STILL_N frames
    # (not "settled for good": it can get bumped in the box later on)
    b["t_boxed"] = first_still(pos[old], (dxy[old] > FAR_R), b["t_removed"] or 0)
    if sponge:
        b["t_wiped"] = settled_from(pos[sponge], REST_TOL)
        # reference = sponge pose when the old disk is boxed (it settles ~3 cm after spawning)
        moved = np.linalg.norm(pos[sponge] - pos[sponge][b["t_boxed"]], axis=1) > MOVE_TOL
        t_pick = first(moved, b["t_boxed"])
    else:
        t_pick = None
    wipe, credits = [], {}
    if sponge and t_pick is not None and b["t_wiped"] and b["t_boxed"] is not None:
        rel = pos[sponge] - pos[old][REF_FRAME]
        lab = wipe_regions(rel[b["t_boxed"]:b["t_wiped"]])
        wipe = wipe_segments(lab, b["t_boxed"])
        credits = wipe_credits(lab, b["t_boxed"])
    if new is not None:
        b["t_installed"] = installed_time(z, demo, pos[new], opening, b["t_wiped"] or 0)
    still_open = np.nonzero(opening > CLOSED_FRAC * omax)[0]
    b["t_closed"] = int(still_open[-1] + 1) if len(still_open) else 0
    if b["t_closed"] >= T:
        flags.append("lid_not_closed_at_end")

    vals = [b[k] for k in BOUNDARIES]
    if any(v is None for v in vals):
        flags.append("missing_event")
    elif any(x >= y for x, y in zip(vals, vals[1:])):
        flags.append("out_of_order")
    if omax < 1.0:
        flags.append("lid_opening_small")

    seen = [w for w, _, _ in wipe]
    wipe_flags = [f"not_credited_{w}" for w in WIPE_REGIONS if w not in credits]
    if len(seen) != len(set(seen)):
        wipe_flags.append("revisit")
    return {"T": T, **b, "t_sponge_pick": t_pick,
            "wipe_order": ">".join(seen), "wipe_segments": json.dumps(wipe),
            "wipe_credit_order": ">".join(sorted(credits, key=credits.get)),
            "wipe_credits": json.dumps(credits),
            "wipe_flags": ";".join(wipe_flags), "lid_max_rad": round(omax, 3),
            "old_obj": old, "new_obj": new, "flags": ";".join(flags), "valid": int(not flags)}


def subtask_per_frame(row: dict) -> np.ndarray:
    """Per-frame subtask index 0..5 from one CSV row."""
    t = np.arange(int(row["T"]))
    s = sum((t >= int(row[k])).astype(int) for k in BOUNDARIES[:-1])
    return np.minimum(s, 5)


def infer_offset(row: dict, h5_actions: np.ndarray) -> tuple[int, int]:
    """No conversion_report.json (batch1/3/4): find the HDF5 start frame by matching actions.

    The LeRobot `action` column is a straight copy of HDF5 `actions`, so the right offset
    matches exactly (checked against batch2's known offsets). Returns (offset, T_lerobot).
    """
    import pandas as pd
    p = hf_hub_download(REPO, f"{LEROBOT}/{row['batch']}/{row['episode']}/data/chunk-000/file-000.parquet",
                        repo_type="dataset")
    a = np.stack(pd.read_parquet(p, columns=["action"])["action"].to_numpy())
    n = len(a)
    errs = {o: float(np.abs(h5_actions[o:o + n] - a).max()) for o in range(0, 21) if o + n <= len(h5_actions)}
    off = min(errs, key=errs.get)
    if errs[off] > 1e-5:
        raise ValueError(f"no exact action match (best offset {off}, err {errs[off]:.1e})")
    return off, n


def to_lerobot_frames(row: dict, h5_source_demo: str | None, h5_actions: np.ndarray | None = None) -> None:
    """Convert HDF5 frame indices to LeRobot v3.0 frame indices, in place.

    The LeRobot conversion sometimes drops the first HDF5 frames: its per-episode
    conversion_report.json gives `hdf_start_frame` (absent = 0), so
    lerobot_t = hdf5_t - hdf_start_frame. `T` becomes the LeRobot length.
    """
    def add_flag(f):
        row["flags"] = (row.get("flags", "") + ";" + f).strip(";")
        row["valid"] = 0

    try:
        rep = json.load(open(hf_hub_download(
            REPO, f"{LEROBOT}/{row['batch']}/{row['episode']}/conversion_report.json",
            repo_type="dataset")))
        off = int(rep.get("hdf_start_frame", 0))
        T_lr = int(rep["output_frames"])
    except Exception:  # noqa: BLE001 - batch1/3/4 have no report: match actions instead
        rep = {}
        try:
            off, T_lr = infer_offset(row, h5_actions)
        except Exception as e:  # noqa: BLE001
            add_flag(f"no_lerobot_alignment:{type(e).__name__}:{e}")
            return
    row["T_hdf5"], row["hdf5_offset"], row["T"] = row.get("T"), off, T_lr
    for k in [*BOUNDARIES, "t_sponge_pick"]:
        if row.get(k) is not None:
            row[k] = min(max(int(row[k]) - off, 0), T_lr)
    if row.get("wipe_credits"):
        row["wipe_credits"] = json.dumps({k: min(max(v - off, 0), T_lr) for k, v in json.loads(row["wipe_credits"]).items()})
    if row.get("wipe_segments"):
        row["wipe_segments"] = json.dumps([(w, min(max(a - off, 0), T_lr), min(max(e - off, 0), T_lr))
                                           for w, a, e in json.loads(row["wipe_segments"])])
    if row["T_hdf5"] is not None and not (0 <= row["T_hdf5"] - off - T_lr <= 1):
        add_flag(f"length_mismatch:{row['T_hdf5']}-{off}vs{T_lr}")
    if h5_source_demo and rep.get("source_demo") and rep["source_demo"] != h5_source_demo:
        add_flag("source_demo_mismatch")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--states", type=Path, default=Path("dataset/dataset_states"))
    ap.add_argument("--out", type=Path, default=Path("dataset/labels/subtask_boundaries.csv"))
    ap.add_argument("--hdf5-frames", action="store_true",
                    help="keep raw HDF5 frame indices (default: convert to LeRobot v3.0 frame indices)")
    args = ap.parse_args()

    files = sorted(f for f in glob.glob(str(args.states / "batch*" / "*.npz"))
                   if not f.endswith(".part.npz"))  # skip files still being written
    rows = []
    for f in files:
        z = np.load(f)
        meta = json.loads(str(z["meta"]))
        demos = sorted(meta["demos"])
        row = {"batch": Path(f).parent.name, "episode": Path(f).stem, "demo": demos[0]}
        try:
            row |= label_episode(z, demos[0])
        except Exception as e:  # noqa: BLE001 - keep going, flag the episode
            row |= {"flags": f"error:{type(e).__name__}:{e}", "valid": 0}
        if len(demos) > 1:
            row["flags"] = (row.get("flags", "") + ";multiple_demos").strip(";")
            row["valid"] = 0
        if not meta["demos"][demos[0]].get("success", True):
            row["flags"] = (row.get("flags", "") + ";not_success").strip(";")
            row["valid"] = 0
        if not args.hdf5_frames:
            to_lerobot_frames(row, meta["demos"][demos[0]].get("source_demo"), z[f"{demos[0]}/actions"])
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["batch", "episode", "demo", "T", "hdf5_offset", "T_hdf5", *BOUNDARIES, "t_sponge_pick",
            "lid_max_rad", "old_obj", "new_obj", "valid", "flags",
            "wipe_order", "wipe_credit_order", "wipe_flags", "wipe_credits", "wipe_segments"]
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n_ok = sum(r.get("valid", 0) for r in rows)
    print(f"{len(rows)} episodes, {n_ok} valid ({100 * n_ok / max(len(rows), 1):.1f}%) -> {args.out}")
    from collections import Counter
    c = Counter(fl for r in rows for fl in r.get("flags", "").split(";") if fl)
    for fl, n in c.most_common():
        print(f"  {n:4d}  {fl}")


if __name__ == "__main__":
    main()
