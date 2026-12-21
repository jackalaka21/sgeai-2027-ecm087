"""lerobot-train, but only on the frames of chosen subtasks: for per-subtask LoRA adapters.

Same command-line arguments as lerobot-train. The subtasks come from the environment, because
lerobot-train's own parser rejects unknown flags:

    SUBTASKS="open the lid" python training/pi05_finetune/train_subtask_lora.py <lerobot-train args>
    SUBTASKS="wipe wall X-;wipe wall X+" ...       # several subtasks: separate with ';'

How: LeRobot's EpisodeAwareSampler picks training frames from each episode's index range. This swaps
it for a sampler over only the frames whose per-frame prompt ("<task> || <done> || <subtask>", written
by add_subtask_prompts.py) names one of SUBTASKS. Data, normalisation stats, model, optimiser,
checkpoints and resume are all lerobot-train's own, unchanged. Each frame still predicts its usual
50-action chunk, which may run into the next subtask, as it does at eval.

Run it through train_pi05.sh (SUBTASK=... INIT=... MODE=lora), which also handles data, smoke test and upload.
"""

from __future__ import annotations

import glob
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lerobot_plugin" / "lerobot_policy_pi05_subtask"))
from lerobot_policy_pi05_subtask.subtasks import SUBTASKS, parse_task_string  # noqa: E402


def wanted_subtasks() -> list[str]:
    raw = os.environ.get("SUBTASKS", "")
    want = [s.strip() for s in raw.split(";") if s.strip()]
    if not want:
        sys.exit("set SUBTASKS, e.g. SUBTASKS='open the lid' (names from subtasks.SUBTASKS, ';'-separated)")
    bad = [s for s in want if s not in SUBTASKS]
    if bad:
        sys.exit(f"unknown subtask(s) {bad}; choose from {SUBTASKS}")
    return want


def dataset_root(argv: list[str]) -> Path:
    for i, a in enumerate(argv):
        if a.startswith("--dataset.root="):
            return Path(a.split("=", 1)[1])
        if a == "--dataset.root" and i + 1 < len(argv):
            return Path(argv[i + 1])
    if os.environ.get("DATASET_ROOT"):  # a resumed run passes only --config_path
        return Path(os.environ["DATASET_ROOT"])
    sys.exit("pass --dataset.root=<prepared dataset> or set DATASET_ROOT (the per-frame subtask prompts are read from it)")


def subtask_frames(root: Path, want: list[str]) -> np.ndarray:
    """Sorted absolute dataset indices of every frame whose prompt names one of `want`."""
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    ok_ti = {int(ti) for name, ti in zip(tasks.index, tasks["task_index"]) if parse_task_string(name)[2] in want}
    if not ok_ti:
        sys.exit(f"no task string in {root}/meta/tasks.parquet names {want}: run add_subtask_prompts.py first")
    out = []
    for f in sorted(glob.glob(str(root / "data" / "*" / "*.parquet"))):
        df = pd.read_parquet(f, columns=["index", "task_index"])
        out.append(df["index"].to_numpy()[df["task_index"].isin(ok_ti).to_numpy()])
    return np.sort(np.concatenate(out)).astype(np.int64)


def segments(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Runs of consecutive indices -> (starts, lengths)."""
    if len(frames) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    breaks = np.flatnonzero(np.diff(frames) != 1) + 1
    starts = frames[np.r_[0, breaks]]
    ends = frames[np.r_[breaks - 1, len(frames) - 1]] + 1
    return starts, ends - starts


def make_sampler_class(base_cls, frames: np.ndarray, label: str):
    class SubtaskSampler(base_cls):
        """EpisodeAwareSampler limited to `frames` (within the episodes and drop-frame limits it was given)."""

        def __init__(self, dataset_from_indices, dataset_to_indices, *args, **kwargs):
            super().__init__(dataset_from_indices, dataset_to_indices, *args, **kwargs)
            # what the base sampler allows: its per-episode [start, start + length) ranges
            ep_starts = self._starts
            ep_ends = self._starts + np.diff(np.r_[0, self._cum_lengths])
            order = np.argsort(ep_starts)
            ep_starts, ep_ends = ep_starts[order], ep_ends[order]
            k = np.searchsorted(ep_starts, frames, side="right") - 1
            inside = (k >= 0) & (frames < ep_ends[np.clip(k, 0, None)])
            keep = frames[inside]
            if len(keep) == 0:
                raise ValueError(f"no training frames for {label}")
            starts, lengths = segments(keep)
            total = int(ep_ends.sum() - ep_starts.sum())
            self._starts = starts
            self._cum_lengths = np.cumsum(lengths)
            self._num_frames = int(self._cum_lengths[-1])
            n_eps = len(np.unique(k[inside]))
            logging.info(f"[subtask sampler] {label}: {self._num_frames} of {total} training frames "
                         f"({100 * self._num_frames / max(total, 1):.1f}%), {n_eps} episodes, {len(starts)} segments")
            print(f"[subtask sampler] {label}: {self._num_frames} of {total} training frames "
                  f"({100 * self._num_frames / max(total, 1):.1f}%), {n_eps} episodes, {len(starts)} segments", flush=True)

    return SubtaskSampler


def main() -> None:
    want = wanted_subtasks()
    root = dataset_root(sys.argv[1:])
    frames = subtask_frames(root, want)
    print(f"[subtask sampler] {want}: {len(frames)} frames in the whole dataset (train + holdout)", flush=True)

    from lerobot.scripts import lerobot_train

    lerobot_train.EpisodeAwareSampler = make_sampler_class(lerobot_train.EpisodeAwareSampler, frames, str(want))
    lerobot_train.main()


if __name__ == "__main__":
    main()
