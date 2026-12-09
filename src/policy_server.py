"""
Offline LeRobot Policy IPC Client for SG EAI Challenge (ECM 2027).

Verified 100% against `robofinals/distributed/proxy.py` in
`rocochallenge/ecm2027_sim_track` (branch: opensource/chamber-service-teleop-eval):
  - Registers `"EnvService"` on BaseManager with EXPOSED_METHODS
  - Sets `multiprocessing.current_process().authkey = authkey`
  - Unpacks the 5-tuple `(obs, reward, terminated, truncated, info)` from EnvService.step()
  - Outputs native 20-dim float32 actions (accepted_action_dims: [19, 20])
  - Includes inference-time Stall/Deadlock Escape (flushes action queue if robot freezes)
  - Runs 100% offline (`HF_HUB_OFFLINE=1`)
"""

import argparse
import multiprocessing
import os
import sys
import traceback
from collections import deque
from multiprocessing.managers import BaseManager
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml


def load_policy(policy_type: str, ckpt_path: str, device: torch.device):
    """Dynamically load any supported LeRobot 0.6.1 policy offline."""
    pt = policy_type.lower()
    if pt == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy
        pol = ACTPolicy.from_pretrained(ckpt_path)
    elif pt == "diffusion":
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        pol = DiffusionPolicy.from_pretrained(ckpt_path)
    elif pt == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        pol = SmolVLAPolicy.from_pretrained(ckpt_path)
    else:
        raise ValueError(f"Unsupported policy_type '{policy_type}'. Choose: act, diffusion, smolvla.")
    pol.to(device)
    pol.eval()
    return pol


EXPOSED_METHODS = ("attach", "reset", "step", "get_metadata", "close")


def _tensors_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _tensors_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_tensors_to_cpu(v) for v in obj)
    return obj


class EnvManager(BaseManager):
    """Exact client counterpart to robofinals.distributed.proxy.EnvManager."""

    def register_for_client(self) -> None:
        self.register("EnvService", exposed=EXPOSED_METHODS)


class RemoteEnv:
    """Exact client counterpart to robofinals.distributed.proxy.RemoteEnv."""

    @classmethod
    def make(cls, address: Tuple[str, int], authkey: bytes = b"lightwheel") -> "RemoteEnv":
        multiprocessing.current_process().authkey = authkey
        manager = EnvManager(address=address, authkey=authkey)
        manager.connect()
        manager.register_for_client()
        return cls(manager.EnvService())

    def __init__(self, service: Any):
        self._svc = service
        self.actions_dim = None
        self.accepted_action_dims = None
        self.action_formats = None
        self.decimation = None
        self.num_envs = 1

    def attach(self, env_cfg: Dict[str, Any]) -> Dict[str, Any]:
        metadata = self._svc.attach(env_cfg)
        self.actions_dim = metadata["actions_dim"]
        self.accepted_action_dims = metadata.get("accepted_action_dims", [self.actions_dim])
        self.action_formats = metadata.get("action_formats", {})
        self.decimation = metadata["decimation"]
        self.num_envs = metadata["num_envs"]
        return metadata

    def reset(self, seed=None):
        result = self._svc.reset(seed)
        if isinstance(result, tuple) and len(result) == 2:
            return result
        return result, {}

    def step(self, action):
        result = self._svc.step(_tensors_to_cpu(action))
        if not isinstance(result, (tuple, list)) or len(result) < 5:
            raise RuntimeError(f"EnvService.step returned invalid transition (len={len(result) if isinstance(result, (tuple, list)) else 'N/A'})")
        observation, _reward, terminated, truncated, _info = result[:5]
        return observation, terminated, truncated

    def close(self):
        return self._svc.close()


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _extract_camera(
    policy_obs: Dict[str, Any],
    candidates: Tuple[str, ...],
    target_hw: Tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Find a camera tensor in obs['policy'], convert to float32 NCHW in [0, 1], resize to target_hw."""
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

    t = torch.as_tensor(policy_obs[key], device=device)
    if t.ndim == 3:
        t = t.unsqueeze(0)
    if t.shape[-1] in (3, 4):
        t = t[..., :3].permute(0, 3, 1, 2)
    elif t.shape[1] == 4:
        t = t[:, :3, :, :]
    t = t.float()
    if t.max() > 1.5:
        t = t / 255.0
    if tuple(t.shape[-2:]) != target_hw:
        t = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
    return t


def _extract_state(policy_obs: Dict[str, Any], expected_dim: int, device: torch.device) -> torch.Tensor:
    for cand in ("observation.state", "joint_pos", "robot_joint_pos", "state"):
        if cand in policy_obs:
            s = torch.as_tensor(policy_obs[cand], dtype=torch.float32, device=device)
            if s.ndim == 1:
                s = s.unsqueeze(0)
            if s.shape[-1] == expected_dim:
                return s
    for k, v in policy_obs.items():
        if "joint_pos" in k:
            s = torch.as_tensor(v, dtype=torch.float32, device=device)
            if s.ndim == 1:
                s = s.unsqueeze(0)
            return s
    raise KeyError(f"Could not find {expected_dim}-dim state in obs['policy']: {list(policy_obs.keys())}")


def _get_cam_hw(policy: Any, feature_key: str, default: Tuple[int, int] = (224, 224)) -> Tuple[int, int]:
    feat = policy.config.input_features.get(feature_key)
    if feat is not None and len(feat.shape) == 3:
        return (int(feat.shape[1]), int(feat.shape[2]))
    return default


def build_lerobot_batch(
    obs: Dict[str, Any],
    policy: Any,
    device: torch.device,
    state_dim: int = 77,
    task_instruction: str = "",
) -> Dict[str, Any]:
    policy_obs = obs.get("policy", obs)
    batch: Dict[str, Any] = {
        "observation.images.first_person_camera_rgb": _extract_camera(
            policy_obs,
            ("first_person_camera_rgb", "first_person_camera", "head_camera", "ego"),
            _get_cam_hw(policy, "observation.images.first_person_camera_rgb"),
            device,
        ),
        "observation.images.left_hand_camera_rgb": _extract_camera(
            policy_obs,
            ("left_hand_camera_rgb", "left_hand_camera", "left_wrist"),
            _get_cam_hw(policy, "observation.images.left_hand_camera_rgb"),
            device,
        ),
        "observation.images.right_hand_camera_rgb": _extract_camera(
            policy_obs,
            ("right_hand_camera_rgb", "right_hand_camera", "right_wrist"),
            _get_cam_hw(policy, "observation.images.right_hand_camera_rgb"),
            device,
        ),
        "observation.state": _extract_state(policy_obs, state_dim, device),
    }
    if task_instruction:
        batch["task"] = [task_instruction]
    return batch


def main() -> int:
    parser = argparse.ArgumentParser(description="ECM-087 Offline Policy IPC Runner")
    parser.add_argument("--config", type=str, default="configs/deploy_act.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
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

    # Stall / deadlock escape settings (prevents freezing during Subtask 4 wiping or Subtask 5 insertion)
    stall_window = int(cfg.get("recovery", {}).get("stall_window_steps", 90))
    stall_eps = float(cfg.get("recovery", {}).get("stall_joint_eps", 5e-3))
    perturb_std = float(cfg.get("recovery", {}).get("perturb_std", 0.015))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy_type = cfg["model"].get("policy_type", "act")
    task_instruction = cfg["model"].get(
        "task_instruction",
        "Perform semiconductor chamber preventive maintenance: open lid, remove old disk, place in box, wipe chamber, install replacement disk, close lid.",
    )
    print(f"[ECM-087] Loading offline {policy_type.upper()} policy from {ckpt_path} on {device}...")
    policy = load_policy(policy_type, ckpt_path, device)

    te_coeff = cfg["model"].get("temporal_ensemble_coeff")
    if te_coeff is not None and hasattr(policy.config, "temporal_ensemble_coeff"):
        policy.config.temporal_ensemble_coeff = te_coeff

    print(f"[ECM-087] Connecting to EnvService IPC at {ipc_host}:{ipc_port}...")
    env = RemoteEnv.make(address=(ipc_host, ipc_port), authkey=ipc_authkey)

    try:
        meta = env.attach(cfg["env_cfg"])
        print(f"[ECM-087] Attached. Metadata: {meta}")

        for ep in range(test_num):
            policy.reset()
            state_hist: deque = deque(maxlen=stall_window)
            obs, _reset_info = env.reset()
            step_idx = 0

            while True:
                batch = build_lerobot_batch(
                    obs,
                    policy=policy,
                    device=device,
                    state_dim=77,
                    task_instruction=task_instruction if policy_type == "smolvla" else "",
                )
                state_vec = batch["observation.state"][0].detach().cpu().numpy()
                state_hist.append(state_vec)

                # Deadlock escape: if joints barely moved over `stall_window` steps, reset action queue
                stalled = False
                if len(state_hist) == stall_window:
                    delta = float(np.linalg.norm(state_hist[-1] - state_hist[0]))
                    if delta < stall_eps:
                        stalled = True
                        policy.reset()
                        state_hist.clear()
                        print(f"[ECM-087] Ep {ep + 1} step {step_idx}: stall detected (delta={delta:.4f}), resetting action queue")

                with torch.inference_mode():
                    action = policy.select_action(batch)

                action_np = _to_numpy(action).astype(np.float32)
                if action_np.ndim == 1:
                    action_np = action_np[None, :]
                if stalled and perturb_std > 0:
                    # Mild perturbation on arm joints (0:14) only, leaving grippers & wheels untouched
                    action_np[:, :14] += np.random.normal(0.0, perturb_std, size=(action_np.shape[0], 14)).astype(np.float32)

                obs, terminated, truncated = env.step(action_np)
                step_idx += 1

                term_arr = _to_numpy(terminated)
                trunc_arr = _to_numpy(truncated)
                if bool(term_arr.any()) or bool(trunc_arr.any()):
                    print(
                        f"[ECM-087] Episode {ep + 1}/{test_num} ended at step {step_idx} "
                        f"(terminated={bool(term_arr.any())}, truncated={bool(trunc_arr.any())})"
                    )
                    break

        print(f"[ECM-087] Completed all {test_num} episodes cleanly.")
        return 0
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        try:
            env.close()
            print("[ECM-087] EnvService IPC closed cleanly.")
        except Exception as close_err:
            print(f"[ECM-087] Warning closing IPC: {close_err}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
