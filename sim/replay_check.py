"""Timing test: how many sim steps is one dataset frame? Replays a recorded demo's actions in the sim.

The sim steps at 50 Hz. The dataset says 30 fps, but the organisers' teleop config records every sim step
(step_hz 50, lerobot_record_stride 1), so one frame may really be one 50 Hz step. If our policy holds each
action for the wrong number of steps, every motion plays back too fast or too slow.

This replays the first frames of a demo open-loop, once holding each action for 1 sim step and once
for 2, and compares the sim's arm joint angles with the ones recorded in the demo. The setting with the
smaller error is the right `action_repeat` for sim/deploy.yaml.

Run with bash sim/replay_check.sh, which runs both steps in our policy container (sim/run_policy.sh):

    python sim/replay_check.py extract --out sim/eval_result/replay_episode.npz   # download one demo (no sim needed)
    python sim/replay_check.py replay  --npz sim/eval_result/replay_episode.npz   # replay it in the running sim

The replay ends by closing the connection, which makes the sim exit (start it again for the next run).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = "sgeaichallenge/ecm2027_sim_data"
LEROBOT = "Roco_ChamberTask_LeRobot_v30"


def extract(args) -> int:
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    folder = f"{LEROBOT}/{args.batch}"
    eps = sorted(f.path.split("/")[-1] for f in HfApi().list_repo_tree(REPO, repo_type="dataset", path_in_repo=folder))
    ep = eps[args.index]
    f = hf_hub_download(REPO, f"{folder}/{ep}/data/chunk-000/file-000.parquet", repo_type="dataset")
    df = pd.read_parquet(f)
    state = np.stack(df["observation.state"]).astype(np.float32)
    action = np.stack(df["action"]).astype(np.float32)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, state=state, action=action, episode=f"{args.batch}/{ep}")
    print(f"{args.batch}/{ep}: {len(state)} frames, state {state.shape[1]}, action {action.shape[1]} -> {out}")
    return 0


def replay(args) -> int:
    import torch
    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from policy_server import STATE_IDX_16, RemoteEnv, find_key, flat_obs, full_env_cfg  # noqa: E402

    d = np.load(args.npz)
    state, action = d["state"], d["action"]
    n = min(args.frames, len(action) - 1)
    arm = STATE_IDX_16[:14]  # the 14 arm joint angles
    cfg = yaml.safe_load(Path(args.config).read_text())
    ipc = cfg["ipc"]
    state_key = cfg["obs_keys"]["observation.state"]

    def arm_of(obs) -> np.ndarray:
        flat = flat_obs(obs)
        return torch.as_tensor(flat[find_key(flat, state_key)]).reshape(-1).float().cpu().numpy()[arm]

    env = RemoteEnv.make(address=(ipc["host"], int(ipc["port"])), authkey=str(ipc["authkey"]).encode())
    results = {}
    try:
        meta = env.attach(full_env_cfg(cfg["env_cfg"]))
        print(f"metadata: {meta}")
        print(f"replaying {n} frames of {d['episode']}")
        for repeat in args.repeats:
            obs, _ = env.reset()
            start = arm_of(obs)
            print(f"\n[repeat {repeat}] arm joints at reset vs demo frame 0: max diff "
                  f"{np.abs(start - state[0, arm]).max():.3f} rad")
            sim = []
            for i in range(n):
                a = action[i][None]   # numpy, like the policy server: the sim converts it
                for _ in range(repeat):
                    obs, terminated, truncated = env.step(a)
                sim.append(arm_of(obs))
                if bool(np.asarray(terminated).any()) or bool(np.asarray(truncated).any()):
                    print(f"  episode ended early at frame {i}")
                    break
                if (i + 1) % 100 == 0:
                    print(f"  frame {i + 1}/{n}")
            sim = np.stack(sim)
            # sim[i] is after action i; compare with demo frames i+1+lag, allowing a small recording offset
            errs = {}
            for lag in range(-3, 6):
                lo, hi = max(0, -lag - 1), min(len(sim), len(state) - 1 - lag)
                if hi - lo > 10:
                    errs[lag] = float(np.sqrt(np.mean((sim[lo:hi] - state[lo + 1 + lag:hi + 1 + lag, arm]) ** 2)))
            best = min(errs, key=errs.get)
            results[repeat] = errs[best]
            print(f"  arm joint error (RMS) vs the demo: {errs[best]:.4f} rad (best frame offset {best:+d})")
    finally:
        env.close()

    print("\n=== result ===")
    for r, e in sorted(results.items()):
        print(f"  action_repeat {r}: RMS error {e:.4f} rad")
    if len(results) > 1:
        win = min(results, key=results.get)
        print(f"-> set model.action_repeat: {win} in sim/deploy.yaml "
              f"(clear winner if its error is well below the others)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract", help="download one demo's actions and states")
    e.add_argument("--batch", default="batch1")
    e.add_argument("--index", type=int, default=0, help="which episode in the batch")
    e.add_argument("--out", default="sim/eval_result/replay_episode.npz")
    r = sub.add_parser("replay", help="replay them in the running sim and compare")
    r.add_argument("--npz", default="sim/eval_result/replay_episode.npz")
    r.add_argument("--config", default="sim/deploy.yaml")
    r.add_argument("--frames", type=int, default=600, help="demo frames to replay")
    r.add_argument("--repeats", type=int, nargs="+", default=[1, 2])
    args = ap.parse_args()
    return extract(args) if args.cmd == "extract" else replay(args)


if __name__ == "__main__":
    sys.exit(main())
