"""ECM-087 leaderboard client: our LeRobot policy over the organisers' gRPC protocol (ecm27.policy.v1).

The submission image's entrypoint. The evaluator starts the image with no arguments and
ECM27_EVAL_ENDPOINT=<host:port>; this connects to it, then loops forever:
    observations (one per environment) -> one 20-dim action per environment -> Step.
The evaluator picks the number of environments N; it stops this process when evaluation is over.
Protocol: https://github.com/rocochallenge/ecm2027_sim_track#participant-policy-interface

Per environment, as sim/policy_server.py does for one: an action queue (re-plan when empty, n_action_steps
actions per re-plan, each held for action_repeat steps) and, for pi05_subtask, the 'Done' memory with
hysteresis. Environments that re-plan on the same step share one batched forward pass.
Per-subtask LoRA adapters (pi05_subtask): the plain checkpoint picks the subtask at every re-plan; while the
confirmed subtask has an adapter, the adapter produces the actions, otherwise the plain checkpoint does.

In the image: checkpoint /opt/ckpt, adapters from /opt/adapters/adapters.json, settings from the baked
sim/deploy.yaml and the image's env (POLICY_TYPE, N_ACTION_STEPS). Outside it, e.g. in the dev image:
    python sim/grpc_client.py --endpoint 127.0.0.1:50000 --policy-type pi05_subtask --n-action-steps 25 \
        --checkpoint hf://.../020000/pretrained_model --adapter "open the lid=hf://.../005000/pretrained_model"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

SIM = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM))

import grpc  # noqa: E402

from ecm27_grpc import PolicyClient, pb  # noqa: E402
from policy_server import (SIM_STEP_S, DoneTracker, SubtaskAdapters, build_frame, fix_action,  # noqa: E402
                           load_policy, resolve_checkpoint, state_subset)

# The nine byte fields of an Observation (README "Observation fields"): little-endian float32, uint8 HWC RGB.
FIELDS = {
    "first_person_camera_rgb": (np.uint8, (480, 640, 3)),
    "left_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "right_hand_camera_rgb": (np.uint8, (224, 224, 3)),
    "actions": (np.dtype("<f4"), (19,)),
    "joint_pos": (np.dtype("<f4"), (77,)),      # relative to the default pose, like the training data
    "joint_vel": (np.dtype("<f4"), (77,)),
    "eef_pos": (np.dtype("<f4"), (2, 3)),
    "eef_quat": (np.dtype("<f4"), (2, 4)),
    "gripper_pos": (np.dtype("<f4"), (2,)),
}
TIMEOUT_S = 300 * 60                     # the evaluator's per-episode wall-clock limit
IMAGE_CKPT = Path("/opt/ckpt")
IMAGE_ADAPTERS = Path("/opt/adapters/adapters.json")


def decode(observation) -> dict[str, np.ndarray]:
    return {name: np.frombuffer(getattr(observation, name), dtype=dtype).reshape(shape).copy()
            for name, (dtype, shape) in FIELDS.items()}


def stack_frames(frames: list[dict]) -> dict:
    """B single frames (as build_frame makes them) -> one batch: tensors stacked, the prompts as a list."""
    return {k: torch.stack([f[k] for f in frames]) if isinstance(frames[0][k], torch.Tensor)
            else [f[k] for f in frames] for k in frames[0]}


class Slot:
    """One environment's policy state; reset when its episode ends."""

    def __init__(self, index: int, votes: int):
        self.index, self.votes, self.episode = index, votes, 0
        self.new_episode()

    def new_episode(self) -> None:
        self.episode += 1
        self.tracker = DoneTracker(self.votes)
        self.queue: deque = deque()
        self.step = 0
        self.adapter: str | None = None
        self.t0 = time.time()

    def tag(self) -> str:
        return f"[env {self.index} ep {self.episode}] {self.step * SIM_STEP_S:6.1f}s"


class Runner:
    def __init__(self, policy, pre, post, cfg: dict, adapters: SubtaskAdapters | None, max_batch: int):
        from lerobot_policy_pi05_subtask.subtasks import SUBTASKS

        self.policy, self.pre, self.post, self.adapters = policy, pre, post, adapters
        m = cfg["model"]
        self.cfg, self.m, self.subtasks = cfg, m, SUBTASKS
        self.is_subtask = m["policy_type"] == "pi05_subtask"
        self.snap = bool(m.get("snap_grippers", True))
        self.repeat = max(1, int(m.get("action_repeat", 1)))
        self.votes = int(m.get("hysteresis", 3))
        self.max_batch = max(1, max_batch)
        self.state_idx: list[int] | None = None
        self.state_idx_known = False
        self.slots: list[Slot] = []

    def prompt(self, slot: Slot) -> str:
        from lerobot_policy_pi05_subtask.subtasks import make_task_string

        return make_task_string(self.m["task"], slot.tracker.done, None) if self.is_subtask else self.m["task"]

    def replan(self, idx: list[int], obs: list[dict]) -> None:
        for s in range(0, len(idx), self.max_batch):
            self._replan(idx[s: s + self.max_batch], obs)

    def _replan(self, idx: list[int], obs: list[dict]) -> None:
        slots = [self.slots[i] for i in idx]
        frames = [build_frame(obs[i], self.cfg["obs_keys"], self.policy, self.state_idx, self.prompt(s))
                  for i, s in zip(idx, slots)]
        t0 = time.time()
        with torch.inference_mode():
            batch = self.pre(stack_frames(frames))
        if self.adapters is not None:
            chunk, preds, switched, used = self.adapters.plan_batch(self.policy, batch, [s.tracker for s in slots])
        else:
            with torch.inference_mode():
                chunk = self.policy.predict_action_chunk(batch)
            preds = [int(p) for p in self.policy.last_subtask] if self.is_subtask else [None] * len(slots)
            switched = [s.tracker.update(p) for s, p in zip(slots, preds)] if self.is_subtask else [False] * len(slots)
            used = ["-"] * len(slots)
        with torch.inference_mode():
            chunk = self.post(chunk[:, : self.policy.config.n_action_steps])
        actions = np.asarray(chunk.detach().float().cpu())
        ms = (time.time() - t0) * 1000
        for j, s in enumerate(slots):
            for a in actions[j]:
                s.queue.extend([a] * self.repeat)
            if self.adapters is not None and used[j] != s.adapter:
                src = (f"adapter {used[j]} ({self.adapters.names[used[j]]})" if used[j] != "-"
                       else "the plain checkpoint")
                print(f"{s.tag()}  actions from {src}")
                s.adapter = used[j]
            if switched[j]:
                print(f"{s.tag()}  -> {self.subtasks[s.tracker.current]}  "
                      f"(done: {', '.join(self.subtasks[i] for i in s.tracker.done)})")
        if not hasattr(self, "_timed"):
            mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
            print(f"[policy] first re-plan: {len(slots)} env(s) in {ms:.0f} ms, GPU memory {mem:.2f} GB")
            self._timed = True

    def run(self, client: PolicyClient) -> int:
        transition = client.get_observation(pb.Empty(), timeout=TIMEOUT_S)
        while True:
            obs = [decode(o) for o in transition.observations]
            n = len(obs)
            if n == 0:
                raise RuntimeError("the evaluator sent no observations")
            if len(self.slots) < n:
                print(f"[policy] {n} environment(s)")
                while len(self.slots) < n:
                    self.slots.append(Slot(len(self.slots), self.votes))
                    if self.is_subtask:
                        print(f"{self.slots[-1].tag()}  start: {self.subtasks[self.slots[-1].tracker.current]}")
            for i, (term, trunc) in enumerate(zip(transition.terminated, transition.truncated)):
                if term or trunc:
                    s = self.slots[i]
                    how = "terminated (task finished)" if term else "truncated (time limit)"
                    print(f"{s.tag()}  ended after {time.time() - s.t0:.0f}s wall time: {how}")
                    s.new_episode()
            if not self.state_idx_known:
                self.state_idx = state_subset(self.policy, self.cfg["obs_keys"], obs[0])
                self.state_idx_known = True

            need = [i for i in range(n) if not self.slots[i].queue]
            if need:
                self.replan(need, obs)
            raw = [self.slots[i].queue.popleft() for i in range(n)]
            request = pb.ActionBatch(actions=[pb.Action(values=fix_action(a, self.snap).tolist()) for a in raw])
            try:
                transition = client.step(request, timeout=TIMEOUT_S)
            except grpc.RpcError as e:
                if e.code() == grpc.StatusCode.FAILED_PRECONDITION:
                    # an environment hit the wall-clock limit and was reset; this batch was NOT applied
                    for i, a in enumerate(raw):
                        self.slots[i].queue.appendleft(a)
                    transition = client.get_observation(pb.Empty(), timeout=TIMEOUT_S)
                    continue
                if e.code() in (grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.CANCELLED):
                    print(f"[policy] evaluator gone ({e.code().name}): exiting")
                    return 0
                raise
            for i in range(n):
                self.slots[i].step += 1


def load_adapters(args, m: dict) -> dict[str, str]:
    if args.adapter:
        return dict(a.split("=", 1) for a in args.adapter)
    if IMAGE_ADAPTERS.is_file():
        return json.loads(IMAGE_ADAPTERS.read_text())
    return m.get("adapters") or {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", default=os.environ.get("ECM27_EVAL_ENDPOINT"),
                    help="host:port of the evaluator (default: $ECM27_EVAL_ENDPOINT)")
    ap.add_argument("--config", default=str(SIM / "deploy.yaml"))
    ap.add_argument("--policy-type", default=os.environ.get("POLICY_TYPE"), choices=["pi05_subtask", "pi05", "act"])
    ap.add_argument("--checkpoint", default=os.environ.get("CHECKPOINT") or (str(IMAGE_CKPT) if IMAGE_CKPT.is_dir() else None),
                    help="local folder or hf://org/repo/subfolder (default: /opt/ckpt in the image, else deploy.yaml)")
    ap.add_argument("--n-action-steps", type=int,
                    default=int(os.environ["N_ACTION_STEPS"]) if os.environ.get("N_ACTION_STEPS") else None,
                    help="actions per re-plan (0 = the checkpoint's own)")
    ap.add_argument("--adapter", action="append", default=[], metavar="SUBTASK=PATH",
                    help="per-subtask LoRA adapter (repeatable; default: the image's /opt/adapters, else deploy.yaml)")
    ap.add_argument("--max-batch", type=int, default=int(os.environ.get("MAX_BATCH", "8")),
                    help="most environments per forward pass (GPU memory)")
    args = ap.parse_args()
    if not args.endpoint:
        ap.error("no endpoint: set ECM27_EVAL_ENDPOINT or pass --endpoint")

    cfg = yaml.safe_load(Path(args.config).read_text())
    m = cfg["model"]
    if args.policy_type:
        m["policy_type"] = args.policy_type
    if args.n_action_steps is not None:
        m["n_action_steps"] = args.n_action_steps or None
    ckpt = resolve_checkpoint(args.checkpoint or m["checkpoint"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[policy] loading {m['policy_type']} from {ckpt} on {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    policy, pre, post = load_policy(m["policy_type"], ckpt, device, m.get("n_action_steps"), m.get("lora_base"))
    n_act = policy.config.output_features["action"].shape[0]
    if n_act not in (19, 20):
        raise SystemExit(f"the policy outputs {n_act}-dim actions; the evaluator takes 19 or 20")
    adapters = load_adapters(args, m)
    subtask_adapters = None
    if adapters:
        if m["policy_type"] != "pi05_subtask":
            raise SystemExit("adapters need policy_type pi05_subtask")
        if (ckpt / "adapter_config.json").exists():
            raise SystemExit("with adapters, the checkpoint must be the plain (full) checkpoint they were trained on")
        subtask_adapters = SubtaskAdapters(policy, adapters, ckpt)
        policy.to(device).eval()
    print(f"[policy] chunk {policy.config.chunk_size}, executing {policy.config.n_action_steps} actions per re-plan, "
          f"each held for {max(1, int(m.get('action_repeat', 1)))} step(s); adapters: {adapters or 'none'}")

    print(f"[policy] connecting to the evaluator at {args.endpoint}")
    channel = grpc.insecure_channel(args.endpoint, options=[("grpc.max_receive_message_length", 64 * 1024 * 1024),
                                                            ("grpc.max_send_message_length", 64 * 1024 * 1024)])
    grpc.channel_ready_future(channel).result(timeout=TIMEOUT_S)
    print("[policy] connected")
    return Runner(policy, pre, post, cfg, subtask_adapters, args.max_batch).run(PolicyClient(channel))


if __name__ == "__main__":
    sys.exit(main())
