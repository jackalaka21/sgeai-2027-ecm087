"""Connection test for the organisers' sim: connect, reset once, print what the robot sees, then close.

Run while `bash sim/run_sim.sh` is waiting in another terminal (same PC):

    bash sim/check_sim.sh          # runs this script INSIDE the sim container (recommended)
    python sim/check_sim.py        # runs it on the host

Why inside: the sim sends camera tensors through PyTorch shared memory, which hands them over via a
socket file in /tmp. The container has its own /tmp, so a client on the host may fail to receive them.

It prints the metadata (action size, control rate) and every observation key with its shape, and saves
one image per camera to sim/eval_result/. Those key names are what sim/policy_server.py has to read.
Closing the connection makes the sim write sim/eval_result/chamber_service_metrics.json and exit.

Needs: python with torch, numpy, pyyaml (pillow optional, for the images). No model is loaded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from policy_server import RemoteEnv  # noqa: E402  (same IPC client our policy uses)


def walk(obj, prefix=""):
    """Yield (key path, value) for every leaf of a nested dict / list observation."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from walk(v, f"{prefix}/{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from walk(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def describe(v) -> str:
    if hasattr(v, "shape"):
        a = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        rng = f" min {a.min():.3g} max {a.max():.3g}" if a.size and np.issubdtype(a.dtype, np.number) else ""
        return f"{type(v).__name__} shape {tuple(a.shape)} {a.dtype}{rng}"
    return f"{type(v).__name__}: {str(v)[:80]}"


def save_images(obs, out: Path) -> None:
    try:
        from PIL import Image
    except ImportError:
        print("(pillow not installed: skipping camera images)")
        return
    for key, v in walk(obs):
        if not hasattr(v, "shape"):
            continue
        a = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
        a = a[0] if a.ndim == 4 else a  # drop the env dimension
        if a.ndim == 3 and a.shape[-1] in (3, 4) and min(a.shape[:2]) >= 32:
            if a.dtype != np.uint8:
                a = (np.clip(a, 0, 1) * 255).astype(np.uint8) if a.max() <= 1.0 else a.astype(np.uint8)
            path = out / f"check_{key.replace('/', '__')}.png"
            Image.fromarray(a[..., :3]).save(path)
            print(f"saved {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="sim/deploy.yaml")
    ap.add_argument("--out", default="sim/eval_result", help="where to save the camera images")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    host, port, key = cfg["ipc"]["host"], int(cfg["ipc"]["port"]), str(cfg["ipc"]["authkey"]).encode()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"connecting to the sim at {host}:{port} ...")
    env = RemoteEnv.make(address=(host, port), authkey=key)
    try:
        meta = env.attach(cfg["env_cfg"])
        print("metadata:", meta)
        obs, _ = env.reset()
        print("\nobservation after reset:")
        for k, v in walk(obs):
            print(f"  {k}: {describe(v)}")
        save_images(obs, out)

        print("\nOK: the sim accepted the connection, reset and returned an observation.")
    finally:
        env.close()
        print("closed; the sim should now write sim/eval_result/chamber_service_metrics.json and exit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
