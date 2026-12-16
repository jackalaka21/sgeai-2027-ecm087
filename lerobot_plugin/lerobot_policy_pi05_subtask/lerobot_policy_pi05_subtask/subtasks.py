"""Subtask vocabulary, per-frame labels, and the 'Done' memory: shared by data prep, training and the policy server.

Per-frame task string stored in the dataset (LeRobot per-frame task_index):

    "<high-level task> || <done subtasks, comma separated> || <current subtask>"

At inference the policy server sends "<high-level task> || <done> || " (empty subtask); the policy
picks the subtask itself (see modeling_pi05_subtask.PI05SubtaskPolicy.predict_subtask) and the
server updates <done> with `update_done`, the same rule used to build the training labels.
"""

from __future__ import annotations

import json

import numpy as np

SEP = " || "

SUBTASKS = [
    "open the lid",            # 0  [0, t_open)
    "take out the old part",   # 1  [t_open, t_removed)
    "pack the old part",       # 2  [t_removed, t_boxed)
    "pick up the sponge",      # 3  [t_boxed, t_sponge_pick)
    "wipe the floor",          # 4  wipe phase, per scorer face (wipe_segments)
    "wipe wall X-",            # 5
    "wipe wall X+",            # 6
    "wipe wall Y-",            # 7
    "wipe wall Y+",            # 8
    "install the new part",    # 9  [t_wiped, t_installed)
    "close the lid",           # 10 [t_installed, T)
]
FACE_TO_SUBTASK = {"floor": 4, "X-": 5, "X+": 6, "Y-": 7, "Y+": 8}
TARGET_SUFFIX = ";\nAction: "  # every subtask target ends with this; it also ends the prompt


def frame_labels(row: dict, T: int) -> np.ndarray:
    """Subtask index for every LeRobot frame of one episode, from a dataset/labels/subtask_boundaries.csv row."""
    b = {k: int(float(row[k])) for k in ["t_open", "t_removed", "t_boxed", "t_sponge_pick", "t_wiped", "t_installed"]}
    lab = np.full(T, -1, dtype=np.int64)
    lab[: b["t_open"]] = 0
    lab[b["t_open"]: b["t_removed"]] = 1
    lab[b["t_removed"]: b["t_boxed"]] = 2
    lab[b["t_boxed"]: b["t_sponge_pick"]] = 3
    lab[b["t_wiped"]: b["t_installed"]] = 9
    lab[b["t_installed"]:] = 10

    # wipe phase: the face being worked on (scorer geometry segments); gaps take the next segment's face
    a, e = b["t_sponge_pick"], b["t_wiped"]
    segs = [(FACE_TO_SUBTASK[f], max(s, a), min(t, e)) for f, s, t in json.loads(row.get("wipe_segments") or "[]")]
    segs = [s for s in segs if s[2] > s[1]]
    if not segs:  # fall back to credit order
        cr = sorted(json.loads(row.get("wipe_credits") or "{}").items(), key=lambda kv: kv[1])
        segs = [(FACE_TO_SUBTASK[f], 0, c) for f, c in cr] or [(4, a, e)]
    cur = a
    for k, s, t in segs:
        lab[cur:max(t, cur)] = k  # from the end of the previous segment up to the end of this one
        cur = max(t, cur)
    lab[cur:e] = segs[-1][0]
    assert (lab >= 0).all(), "unlabelled frames"
    return lab


def update_done(done: list[int], prev: int | None, new: int) -> list[int]:
    """When the subtask switches prev -> new, prev is done. Same rule in training labels and at eval."""
    if prev is not None and new != prev and prev not in done:
        return [*done, prev]
    return done


def corrupt_done(done: list[int], rng: np.random.Generator) -> list[int]:
    """Training-only noise on the 'Done' memory (against exposure bias): drop one item, or append one
    subtask that is not done (possibly the current one, which is what a flicker at eval produces).
    The target subtask is left untouched, so the model learns to trust the images over a wrong memory."""
    not_done = [i for i in range(len(SUBTASKS)) if i not in done]
    if done and (not not_done or rng.random() < 0.5):
        drop = int(rng.integers(len(done)))
        return done[:drop] + done[drop + 1:]
    return [*done, int(rng.choice(not_done))]


def parse_done(done_text: str) -> list[int]:
    """Inverse of the Done part of make_task_string."""
    return [SUBTASKS.index(s) for s in (x.strip() for x in done_text.split(",")) if s]


def frame_prompts(task: str, lab: np.ndarray) -> list[str]:
    """Per-frame task strings '<task> || <done> || <subtask>' following `update_done`."""
    out, done, prev = [], [], None
    cache = {}
    for k in lab.tolist():
        done = update_done(done, prev, k)
        prev = k
        key = (tuple(done), k)
        if key not in cache:
            cache[key] = make_task_string(task, done, k)
        out.append(cache[key])
    return out


def make_task_string(task: str, done: list[int], current: int | None) -> str:
    return SEP.join([task, ", ".join(SUBTASKS[i] for i in done), "" if current is None else SUBTASKS[current]])


def parse_task_string(s: str) -> tuple[str, str, str | None]:
    """-> (task, done_text, subtask or None). A plain task string (no SEP) has no memory and no subtask."""
    parts = s.split(SEP)
    if len(parts) != 3:
        return s.strip(), "", None
    task, done, sub = (p.strip() for p in parts)
    return task, done, (sub or None)
