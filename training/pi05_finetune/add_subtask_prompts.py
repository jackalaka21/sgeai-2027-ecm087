"""Write per-frame subtask prompts into a prepared pi05 dataset (run 2, policy type pi05_subtask).

Each frame's task becomes "<task> || <done subtasks> || <current subtask>" (see
lerobot_policy_pi05_subtask/subtasks.py), using LeRobot's per-frame task_index:
  data/*.parquet         task_index rewritten per frame
  meta/tasks.parquet     the new task strings (row i = task_index i)
  meta/episodes/*        'tasks' column = the strings each episode uses
  meta/info.json         total_tasks
  meta/ecm087_split.json episodes without valid labels removed (original kept as ecm087_split_all.json)
  meta/ecm087_subtasks.json  the subtask vocabulary

Needs meta/ecm087_episodes.csv from prepare_pi05_dataset.py. Safe to re-run (it re-derives from the base task).

    python training/pi05_finetune/add_subtask_prompts.py --root /workspace/data/ecm087_pi05
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lerobot_plugin" / "lerobot_policy_pi05_subtask"))
from lerobot_policy_pi05_subtask.subtasks import SEP, SUBTASKS, frame_labels, frame_prompts, parse_task_string  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=Path("dataset/labels/subtask_boundaries.csv"))
    args = ap.parse_args()
    meta = args.root / "meta"

    ep_map = {int(r["episode_index"]): r["episode"] for r in csv.DictReader(open(meta / "ecm087_episodes.csv"))}
    labels = {r["episode"]: r for r in csv.DictReader(open(args.labels))}
    old_tasks = pd.read_parquet(meta / "tasks.parquet")
    old_names = list(old_tasks.sort_values("task_index").index)

    strings: dict[str, int] = {}
    def idx(s: str) -> int:
        return strings.setdefault(s, len(strings))

    ep_tasks: dict[int, list[str]] = {}
    bad: dict[int, str] = {}
    files = sorted(glob.glob(str(args.root / "data" / "*" / "*.parquet")))
    for f in files:
        df = pd.read_parquet(f)
        new_ti = df["task_index"].copy()
        for ep, g in df.groupby("episode_index", sort=False):
            g = g.sort_values("frame_index")
            base = parse_task_string(old_names[int(g["task_index"].iloc[0])])[0]
            row = labels.get(ep_map.get(int(ep), ""))
            reason = None
            if row is None:
                reason = "no label row"
            elif row["valid"] != "1":
                reason = f"invalid label ({row['flags']})"
            elif int(row["T"]) != len(g):
                reason = f"length mismatch label T={row['T']} vs {len(g)} frames"
            if reason:
                bad[int(ep)] = reason
                prompts = [base] * len(g)
            else:
                prompts = frame_prompts(base, frame_labels(row, len(g)))
            new_ti.loc[g.index] = [idx(p) for p in prompts]
            ep_tasks[int(ep)] = list(dict.fromkeys(prompts))
        df["task_index"] = new_ti.astype(df["task_index"].dtype)
        df.to_parquet(f, index=False)

    names = sorted(strings, key=strings.get)
    pd.DataFrame({"task_index": range(len(names))}, index=pd.Index(names, name="task")).to_parquet(meta / "tasks.parquet")

    for f in sorted(glob.glob(str(meta / "episodes" / "*" / "*.parquet"))):
        e = pd.read_parquet(f)
        e["tasks"] = [ep_tasks.get(int(i), list(t)) for i, t in zip(e["episode_index"], e["tasks"])]
        e.to_parquet(f, index=False)

    info = json.loads((meta / "info.json").read_text())
    info["total_tasks"] = len(names)
    (meta / "info.json").write_text(json.dumps(info, indent=4))

    split_all = meta / "ecm087_split_all.json"
    if not split_all.exists():
        split_all.write_text((meta / "ecm087_split.json").read_text())
    split = json.loads(split_all.read_text())
    split = {k: [i for i in v if i not in bad] for k, v in split.items()}
    (meta / "ecm087_split.json").write_text(json.dumps(split))
    (meta / "ecm087_subtasks.json").write_text(json.dumps({"subtasks": SUBTASKS, "sep": SEP}, indent=2))

    print(f"{len(ep_tasks)} episodes, {len(names)} distinct prompts; excluded {len(bad)}: {bad}")
    print(f"split: {len(split['train'])} train / {len(split['holdout'])} holdout")
    print("example:", names[min(5, len(names) - 1)].replace("\n", "\\n"))


if __name__ == "__main__":
    main()
