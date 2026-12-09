"""
Offline LeRobot ACT IPC Policy Client for SG EAI Challenge (ECM 2027).

Connects to the official Chamber Service simulator container via Python
multiprocessing.managers.BaseManager IPC (default 127.0.0.1:50000, authkey=b"lightwheel")
using the 5 whitelisted methods: attach, reset, step, get_metadata, close.

Runs 100% offline (HF_HUB_OFFLINE=1) with baked-in model weights.
"""

import argparse
import os
import sys
import traceback
from multiprocessing.managers import BaseManager
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from lerobot.policies.act.modeling_act import ACTPolicy


class EnvIPCManager(BaseManager):
    """Client manager matching the official Chamber Service env_server.py IPC."""
    pass


# Register the 5 whitelisted remote methods exposed by env_server.py
for _method in ("attach", "reset", "step", "get_metadata", "close"):
    EnvIPCManager.register(_method)


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _extract_camera(policy_obs: Dict[str, Any], candidates: Tuple[str, ...], device: torch.device) -> torch.Tensor:
    """Find a camera tensor in obs['policy'], convert to float32 NCHW in [0, 1], resize to 224x224."""
    key = None
    for cand in candidates:
        for k in policy_obs.keys():
            if k == cand or k.startswith(cand):
                key = k
                break
        if key is not None:
            break
    if key is None:
        raise KeyError(f"None of camera keys {candidates} found in obs['policy']: {list(policy_obs.keys())}")

    img = policy_obs[key]
    t = torch.as_tensor(img, device=device)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    # Convert NHWC -> NCHW if needed
    if t.shape[-1] in (3, 4):
        t = t[..., :3].permute(0, 3, 1, 2)
    elif t.shape[1] == 4:
        t = t[:, :3, :, :]
    t = t.float()
    if t.max() > 1.5:
        t = t / 255.0
    if t.shape[-2:] != (224, 224):
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
    return t


def _extract_state(policy_obs: Dict[str, Any], expected_dim: int, device: torch.device) -> torch.Tensor:
    """Extract 77-dim proprioceptive state (joint_pos) from obs['policy']."""
    for cand in ("observation.state", "joint_pos", "robot_joint_pos", "state"):
        if cand in policy_obs:
            s = torch.as_tensor(policy_obs[cand], dtype=torch.float32, device=device)
            if s.ndim == 1:
                s = s.unsqueeze(0)
            if s.shape[-1] == expected_dim:
                return s
    # Fallback: search for any key containing joint_pos
    for k, v in policy_obs.items():
        if "joint_pos" in k:
            s = torch.as_tensor(v, dtype=torch.float32, device=device)
            if s.ndim == 1:
                s = s.unsqueeze(0)
            return s
    raise KeyError(f"Could not find {expected_dim}-dim state in obs['policy']: {list(policy_obs.keys())}")


def build_lerobot_batch(obs: Dict[str, Any], device: torch.device, state_dim: int = 77) -> Dict[str, torch.Tensor]:
    """Map simulator observation dict into the exact input feature keys expected by ecm27_sim_track ACT."""
    policy_obs = obs.get("policy", obs)
    return {
        "observation.images.first_person_camera_rgb": _extract_camera(
            policy_obs,
            ("first_person_camera_rgb", "first_person_camera", "head_camera", "ego"),
            device,
        ),
        "observation.images.left_hand_camera_rgb": _extract_camera(
            policy_obs,
            ("left_hand_camera_rgb", "left_hand_camera", "left_wrist"),
            device,
        ),
        "observation.images.right_hand_camera_rgb": _extract_camera(
            policy_obs,
            ("right_hand_camera_rgb", "right_hand_camera", "right_wrist"),
            device,
        ),
        "observation.state": _extract_state(policy_obs, state_dim, device),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="ECM-087 Offline ACT IPC Policy Runner")
    parser.add_argument("--config", type=str, default="configs/deploy_act.yaml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Override checkpoint path")
    parser.add_argument("--ipc-host", type=str, default=None)
    parser.add_argument("--ipc-port", type=int, default=None)
    parser.add_argument("--test-num", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    ckpt_path = args.checkpoint or cfg["model"]["checkpoint_path"]
    ipc_host = args.ipc_host or os.environ.get("IPC_HOST", cfg["ipc"]["host"])
    ipc_port = args.ipc_port or int(os.environ.get("IPC_PORT", cfg["ipc"]["port"]))
    ipc_authkey = os.environ.get("IPC_AUTHKEY", cfg["ipc"]["authkey"]).encode("utf-8")
    test_num = args.test_num or int(cfg["eval"]["test_num"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ECM-087] Loading offline ACT policy from {ckpt_path} on {device}...")
    policy = ACTPolicy.from_pretrained(ckpt_path)
    policy.to(device)
    policy.eval()

    # Optional runtime override for temporal ensembling
    te_coeff = cfg["model"].get("temporal_ensemble_coeff")
    if te_coeff is not None and hasattr(policy.config, "temporal_ensemble_coeff"):
        policy.config.temporal_ensemble_coeff = te_coeff

    print(f"[ECM-087] Connecting to simulator IPC at {ipc_host}:{ipc_port}...")
    manager = EnvIPCManager(address=(ipc_host, ipc_port), authkey=ipc_authkey)
    manager.connect()

    try:
        meta = manager.attach(cfg["env_cfg"])._getvalue()
        print(f"[ECM-087] Attached to simulator. Metadata: {meta}")

        for ep in range(test_num):
            policy.reset()
            obs, _reset_info = manager.reset()._getvalue()
            step_idx = 0
            while True:
                batch = build_lerobot_batch(obs, device=device, state_dim=77)
                with torch.inference_mode():
                    action = policy.select_action(batch)
                # Ensure shape (num_envs, 20) float32 — simulator natively accepts 20D wheel actions
                action_np = _to_numpy(action).astype(np.float32)
                if action_np.ndim == 1:
                    action_np = action_np[None, :]

                obs, terminated, truncated = manager.step(action_np)._getvalue()
                step_idx += 1

                term_arr = _to_numpy(terminated)
                trunc_arr = _to_numpy(truncated)
                if bool(term_arr.any()) or bool(trunc_arr.any()):
                    print(
                        f"[ECM-087] Episode {ep + 1}/{test_num} finished at step {step_idx} "
                        f"(terminated={bool(term_arr.any())}, truncated={bool(trunc_arr.any())})"
                    )
                    break

        print(f"[ECM-087] Completed all {test_num} evaluation episodes cleanly.")
        return 0
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        # Always close IPC so the simulator writes chamber_service_metrics.json and exits cleanly
        try:
            manager.close()
            print("[ECM-087] Simulator IPC closed cleanly.")
        except Exception as close_err:
            print(f"[ECM-087] Warning while closing IPC: {close_err}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
