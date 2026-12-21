"""ECM-087 policy server: drives the organisers' sim with our LeRobot policy over the sim's IPC protocol.
It runs in our policy container: sim/run_policy.sh on the 5060 Ti PC, and as the submission image's command.

    bash sim/run_sim.sh                                   # terminal 1: the sim, waits on 127.0.0.1:50000
    bash sim/run_policy.sh                                # terminal 2: this script, settings from sim/deploy.yaml
    bash sim/run_policy.sh python sim/policy_server.py --policy-type act --n-action-steps 1 \
        --checkpoint hf://sgeaichallenge/ecm27_sim_track/checkpoint-50000/pretrained_model   # official baseline
    bash sim/run_policy.sh python sim/policy_server.py --policy-type pi05_subtask --n-action-steps 25 \
        --checkpoint hf://sgeai-ecm087/ecm087-checkpoints/pi05-run2-subtask/005000/pretrained_model --episodes 1

Per episode:
    reset -> loop { when the action queue is empty: build the frame (3 cameras, state subset, prompt),
                    preprocess, predict a chunk, postprocess, queue n_action_steps actions;
                    send one 20-dim action per sim step } until terminated / truncated (900 s sim time).

pi05_subtask: each re-plan the model picks the current subtask itself (policy.last_subtask). The server
keeps the 'Done' memory with the same rule as training (subtasks.update_done), plus hysteresis: a new
subtask only counts after `hysteresis` re-plans in a row agree, so one wrong guess can't mark a subtask done.

Logs: sim/eval_result/<run>/ep<N>.csv (one row per re-plan: subtask, Done, inference time, GPU memory).
The score itself is written by the sim (sim/eval_result/chamber_service_metrics.json) when we close.

IPC protocol: same as robofinals/distributed/proxy.py in the image's commit (1fd0e3ea9): the policy may only
call attach, reset, step, get_metadata, close; step returns (obs, reward, terminated, truncated, info) on the
wire and reward/info are dropped here.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
import sys
import time
import traceback
from collections import deque
from multiprocessing.managers import BaseManager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "lerobot_plugin" / "lerobot_policy_pi05_subtask"))  # if the plugin isn't pip-installed

# The 16 state dims pi0.5 was trained on, as indices into the sim's 77-dim joint positions.
# Must match STATE_IDX in training/pi05_finetune/prepare_pi05_dataset.py.
STATE_IDX_16 = [50, 53, 55, 57, 59, 61, 63,   # left arm joints 1-7
                51, 54, 56, 58, 60, 62, 64,   # right arm joints 1-7
                65, 69]                       # left / right gripper
ARM_STATE_DIMS = 14                           # first 14 of the subset: used for stall detection
QUAT_SLICES = (slice(3, 7), slice(10, 14))    # wxyz of the left / right hand pose in the 20-dim action
GRIPPER_DIMS = (14, 15)                       # +-1 in the demos
SIM_STEP_S = 4 / 200                          # Galbot-Mobile: physics dt 1/200 s x decimation 4 = 50 Hz control

# Settings the organisers' eval client (robofinals/applications/eval/entrypoints/policy.py) always sends on
# attach. The sim reads them as attributes, so leaving one out can crash it or switch features off
# (e.g. replay_cfgs.add_camera_to_observation). deploy.yaml's env_cfg is applied on top.
ENV_CFG_DEFAULTS: dict[str, Any] = {
    "scene_backend": "robocasa", "task_backend": "robocasa",
    "device": "cuda:0", "robot_scale": 1.0, "first_person_view": False,
    "disable_fabric": False, "num_envs": 1, "usd_simplify": False,
    "video": False, "for_rl": False, "variant": "Visual",
    "concatenate_terms": False, "distributed": False, "physics_backend": None,
    "seed": 42, "sources": None, "object_projects": None,
    "execute_mode": "eval", "replay_cfgs": {"add_camera_to_observation": True},
    "enable_full_local_scene": False,
}


def _sim_dotdict_class() -> type:
    """The sim reads env_cfg by attribute (env_cfg.task), so a plain dict fails on attach with
    "'dict' object has no attribute 'task'". The organisers' client sends robofinals.distributed.restful.DotDict
    (a dict subclass). That package isn't in our container, so register a stand-in under the same module path:
    pickle then sends a reference to that name, and the sim rebuilds it as its own DotDict."""
    import types

    name = "robofinals.distributed.restful"
    mod = sys.modules.get(name)
    if mod is not None and hasattr(mod, "DotDict"):
        return mod.DotDict
    for parent in ("robofinals", "robofinals.distributed"):
        sys.modules.setdefault(parent, types.ModuleType(parent))
    mod = sys.modules.setdefault(name, types.ModuleType(name))

    class DotDict(dict):
        __getattr__ = dict.get
        __setattr__ = dict.__setitem__
        __delattr__ = dict.__delitem__

    DotDict.__module__, DotDict.__qualname__ = name, "DotDict"
    mod.DotDict = DotDict
    return DotDict


def full_env_cfg(env_cfg: dict[str, Any] | None) -> dict[str, Any]:
    return _sim_dotdict_class()({**ENV_CFG_DEFAULTS, **(env_cfg or {})})


# ----------------------------------------------------------------------------- IPC client (proxy.py)
EXPOSED_METHODS = ("attach", "reset", "step", "get_metadata", "close")
TRANSPORT_HINT = (
    "could not receive the sim's observation. The sim sends PyTorch tensors, whose shared-memory file handles "
    "come through a socket in the sim's temp folder, so this process must see that folder at the same path and "
    "run as root like the sim. Start the sim with sim/run_sim.sh and this with sim/run_policy.sh: both use "
    "/tmp/ecm087-ipc as TMPDIR.")


def _receiving(call, *args):
    """Run an IPC call; turn the cryptic error of a failed tensor hand-over into an explanation."""
    try:
        return call(*args)
    except (FileNotFoundError, PermissionError, ConnectionRefusedError) as e:
        raise RuntimeError(f"{TRANSPORT_HINT} ({type(e).__name__}: {e})") from e


def _tensors_to_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _tensors_to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_tensors_to_cpu(v) for v in obj)
    return obj


class EnvManager(BaseManager):
    def register_for_client(self) -> None:
        self.register("EnvService", exposed=EXPOSED_METHODS)


class RemoteEnv:
    """Client side of robofinals.distributed.proxy (same calls, same return values)."""

    @classmethod
    def make(cls, address: tuple[str, int], authkey: bytes = b"lightwheel") -> RemoteEnv:
        multiprocessing.current_process().authkey = authkey
        manager = EnvManager(address=address, authkey=authkey)
        manager.connect()
        manager.register_for_client()
        return cls(manager.EnvService())

    def __init__(self, service: Any):
        self._svc = service
        self.actions_dim = None
        self.accepted_action_dims = None
        self.decimation = None
        self.num_envs = 1

    def attach(self, env_cfg: dict[str, Any]) -> dict[str, Any]:
        metadata = self._svc.attach(env_cfg)
        self.actions_dim = metadata["actions_dim"]
        self.accepted_action_dims = metadata.get("accepted_action_dims", [self.actions_dim])
        self.decimation = metadata["decimation"]
        self.num_envs = metadata["num_envs"]
        return metadata

    def reset(self, seed=None):
        result = _receiving(self._svc.reset, seed)
        if isinstance(result, tuple) and len(result) == 2:
            return result
        return result, {}

    def step(self, action):
        result = _receiving(self._svc.step, _tensors_to_cpu(action))
        if not isinstance(result, (tuple, list)) or len(result) < 5:
            raise RuntimeError("environment service returned an invalid transition")
        observation, _reward, terminated, truncated, _info = result[:5]
        return observation, terminated, truncated

    def close(self):
        return self._svc.close()


# ----------------------------------------------------------------------------- policy loading
def resolve_checkpoint(path: str) -> Path:
    """Local folder, or hf://<org>/<repo>/<subfolder> (downloads only that subfolder)."""
    if not path.startswith("hf://"):
        return Path(path)
    from huggingface_hub import snapshot_download

    org, repo, *sub = path[len("hf://"):].split("/")
    sub = "/".join(sub)
    local = snapshot_download(f"{org}/{repo}", allow_patterns=[f"{sub}/*"])
    return Path(local) / sub


def policy_class(policy_type: str):
    if policy_type == "pi05_subtask":
        from lerobot_policy_pi05_subtask.modeling_pi05_subtask import PI05SubtaskPolicy
        return PI05SubtaskPolicy
    if policy_type == "pi05":
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        return PI05Policy
    if policy_type == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy
        return ACTPolicy
    raise ValueError(f"policy_type must be pi05_subtask, pi05 or act, got {policy_type!r}")


def checked_from_pretrained(cls, path, policy_type: str, **kwargs):
    """from_pretrained that fails loudly if the weights didn't load.

    LeRobot's pi0.5 loader catches its own loading errors, prints a warning and returns a randomly
    initialised model; this turns that into an error. ACT is loaded with strict=True for the same reason.
    """
    import contextlib
    import io

    if policy_type == "act":
        return cls.from_pretrained(path, strict=True, **kwargs)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        policy = cls.from_pretrained(path, **kwargs)
    out = buf.getvalue()
    print(out, end="")
    if "All keys loaded successfully" not in out:
        raise RuntimeError(f"the pi0.5 weights did NOT load from {path} (messages above). "
                           "Refusing to run a randomly initialised model.")
    return policy


def load_policy(policy_type: str, ckpt: Path, device: torch.device, n_action_steps: int | None,
                lora_base: str | None):
    """Load the policy and the pre/post-processors saved with it (normalisation, tokenizer, prompt)."""
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    cls = policy_class(policy_type)
    saved_type = json.loads((ckpt / "config.json").read_text()).get("type")
    if saved_type != policy_type:
        raise ValueError(f"{ckpt} holds a {saved_type!r} policy, but policy_type is {policy_type!r}: "
                         "set --policy-type (or model.policy_type in sim/deploy.yaml) to match")
    if (ckpt / "adapter_config.json").exists():
        # LoRA checkpoint: the adapter names a base folder on the training pod, which doesn't exist here.
        from peft import PeftModel

        cfg = PreTrainedConfig.from_pretrained(ckpt)
        base = lora_base or "lerobot/pi05_base"
        print(f"[policy] LoRA checkpoint: base weights from {base}, adapter from {ckpt}")
        policy = checked_from_pretrained(cls, base, policy_type, config=cfg)
        policy = PeftModel.from_pretrained(policy, str(ckpt)).merge_and_unload()
    else:
        policy = checked_from_pretrained(cls, ckpt, policy_type)
    if n_action_steps:
        policy.config.n_action_steps = min(int(n_action_steps), policy.config.chunk_size)
    policy.to(device).eval()
    # inputs must land where the model is, whatever device the checkpoint was saved with
    pre, post = make_pre_post_processors(
        policy.config, pretrained_path=str(ckpt),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return policy, pre, post


# ----------------------------------------------------------------------------- observation -> frame
class SubtaskAdapters:
    """Per-subtask LoRA adapters on top of one plain pi05_subtask checkpoint, switched at every re-plan.

    The plain checkpoint (adapters off) always picks the subtask, so an adapter trained only on its own
    subtask's frames can't trap the robot in that subtask. The adapter for the confirmed subtask, if
    there is one, then produces the action chunk; other subtasks use the plain checkpoint.
    Adapters are injected into `policy` in place: the same object runs with or without them.
    """

    def __init__(self, policy, adapters: dict[str, str], base_ckpt: Path):
        from lerobot_policy_pi05_subtask.subtasks import SUBTASKS
        from peft import PeftModel

        self.by_subtask: dict[int, str] = {}
        self.peft = None
        for i, (subtask, path) in enumerate(adapters.items()):
            if subtask not in SUBTASKS:
                raise ValueError(f"adapters: unknown subtask {subtask!r}; choose from {SUBTASKS}")
            ckpt = resolve_checkpoint(str(path))
            if not (ckpt / "adapter_config.json").exists():
                raise ValueError(f"adapters[{subtask!r}] = {path}: not a LoRA adapter (no adapter_config.json)")
            check_same_stats(base_ckpt, ckpt, subtask)
            name = f"a{i}"
            if self.peft is None:
                self.peft = PeftModel.from_pretrained(policy, str(ckpt), adapter_name=name)
            else:
                self.peft.load_adapter(str(ckpt), adapter_name=name)
            self.by_subtask[SUBTASKS.index(subtask)] = name
            print(f"[policy] adapter {name} for {subtask!r}: {ckpt}")
        self.names = {v: SUBTASKS[k] for k, v in self.by_subtask.items()}

    def use(self, name: str | None) -> None:
        """Switch to one adapter, or (None) to the plain checkpoint. Call outside inference_mode."""
        if name is None:
            self.peft.base_model.disable_adapter_layers()
        else:
            self.peft.base_model.enable_adapter_layers()
            self.peft.set_adapter(name)

    def plan(self, policy, batch, tracker) -> tuple[torch.Tensor, int, bool, str]:
        """One re-plan -> (action chunk, predicted subtask, switch confirmed, adapter used or '-')."""
        self.use(None)
        with torch.inference_mode():
            idx, _ = policy.predict_subtask(batch)
        pred = int(idx[0])
        switched = tracker.update(pred)
        name = self.by_subtask.get(tracker.current)
        self.use(name)
        with torch.inference_mode():
            # with an adapter: act on the confirmed subtask (what the adapter was trained for);
            # without: exactly as the plain server does, on this re-plan's prediction
            chunk = policy.predict_action_chunk(batch, subtask=[tracker.current if name else pred])
        return chunk, pred, switched, name or "-"


def check_same_stats(base_ckpt: Path, adapter_ckpt: Path, subtask: str) -> None:
    """The server normalises with the base checkpoint's processors: the adapter must have been trained with the same stats."""
    from safetensors.torch import load_file

    for f in sorted(base_ckpt.glob("policy_*processor*.safetensors")):
        g = adapter_ckpt / f.name
        if not g.exists():
            raise ValueError(f"adapter {subtask!r}: {g.name} missing; was it trained on a different setup?")
        a, b = load_file(str(f)), load_file(str(g))
        bad = [k for k in a if k not in b or a[k].shape != b[k].shape or not torch.allclose(a[k], b[k], atol=1e-5)]
        if bad:
            raise ValueError(f"adapter {subtask!r} was trained with different normalisation stats than the base "
                             f"checkpoint ({f.name}: {bad[:4]}). Train it on the same prepared dataset.")


def flat_obs(obs: dict[str, Any]) -> dict[str, Any]:
    """One flat dict of observations, built like the organisers' LeRobot exporter (flatten_obs_for_lerobot),
    which produced the training data: obs['policy'] with its 'camera_obs' sub-dict unpacked, then
    obs['embodiment_general_obs'] for keys not already present."""
    pol = obs.get("policy", obs)
    out = dict(pol) if isinstance(pol, dict) else {}
    cams = out.pop("camera_obs", None)
    if isinstance(cams, dict):
        out.update(cams)
    gen = obs.get("embodiment_general_obs")
    if isinstance(gen, dict):
        for k, v in gen.items():
            out.setdefault(k, v)
    return out


def find_key(flat: dict[str, Any], name: str) -> str:
    if name in flat:
        return name
    hits = [k for k in flat if k.startswith(name)]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"observation key {name!r} not found (or ambiguous: {hits}). Available: {sorted(flat)}. "
                   "Fix obs_keys in sim/deploy.yaml (run sim/check_sim.sh to see the names).")


def to_image(x: Any, hw: tuple[int, int] | None) -> torch.Tensor:
    """Sim camera (1, H, W, 3) uint8 or similar -> (3, H, W) float32 in [0, 1], as LeRobot datasets give."""
    t = torch.as_tensor(x)
    if t.ndim == 4:
        t = t[0]
    if t.shape[-1] in (3, 4):
        t = t[..., :3].permute(2, 0, 1)
    if t.dtype == torch.uint8:
        t = t.float() / 255.0
    else:  # the exporter stored np.clip(img, 0, 255).astype(uint8): the sim gives 0-255 floats
        t = t.float()
        if t.max() > 1.5:
            t = t.clamp(0, 255).floor() / 255.0
    if hw and tuple(t.shape[-2:]) != tuple(hw):
        t = torch.nn.functional.interpolate(t[None], size=hw, mode="bilinear", align_corners=False)[0]
    return t.contiguous()


def build_frame(obs, obs_keys: dict[str, str], policy, state_idx: list[int] | None, task: str) -> dict[str, Any]:
    flat = flat_obs(obs)
    frame: dict[str, Any] = {}
    for feature, ft in policy.config.input_features.items():
        if feature not in obs_keys:
            raise KeyError(f"no sim key for policy input {feature!r}: add it to obs_keys in sim/deploy.yaml")
        raw = flat[find_key(flat, obs_keys[feature])]
        if feature.startswith("observation.images."):
            frame[feature] = to_image(raw, tuple(ft.shape[-2:]))
        else:
            s = torch.as_tensor(raw, dtype=torch.float32).reshape(-1)
            if state_idx is not None:
                s = s[state_idx]
            if s.shape[0] != ft.shape[0]:
                raise ValueError(f"{feature}: got {s.shape[0]} values, the policy expects {ft.shape[0]}")
            frame[feature] = s
    frame["task"] = task
    return frame


def state_subset(policy, obs_keys, obs) -> list[int] | None:
    """Pick the state indices from what the checkpoint was trained on: 16 dims -> STATE_IDX_16, 77 -> all."""
    ft = policy.config.input_features.get("observation.state")
    if ft is None:
        return None
    n_sim = torch.as_tensor(flat_obs(obs)[find_key(flat_obs(obs), obs_keys["observation.state"])]).reshape(-1).shape[0]
    if ft.shape[0] == n_sim:
        return None
    if ft.shape[0] == len(STATE_IDX_16) and n_sim == 77:
        return STATE_IDX_16
    raise ValueError(f"the sim gives {n_sim} state values, the policy expects {ft.shape[0]}: no known mapping")


def fix_action(a: np.ndarray, snap_grippers: bool, right_gripper_threshold: float = 0.0) -> np.ndarray:
    a = a.astype(np.float32).copy()
    for sl in QUAT_SLICES:  # the model's quaternions are close to, not exactly, unit length
        n = np.linalg.norm(a[sl])
        if n > 1e-6:
            a[sl] /= n
    if snap_grippers:
        # Left gripper (14) stays at neutral 0.0; right gripper (15) uses tunable threshold
        a[GRIPPER_DIMS[0]] = 1.0 if a[GRIPPER_DIMS[0]] >= 0.0 else -1.0
        a[GRIPPER_DIMS[1]] = 1.0 if a[GRIPPER_DIMS[1]] >= right_gripper_threshold else -1.0
    return a


# ----------------------------------------------------------------------------- optional 3-cam HUD video recorder
class EpisodeVideoRecorder:
    """Records synchronized 3-camera side-by-side MP4 with a subtask/Done HUD bar using PyAV + Pillow."""

    def __init__(self, path: Path, fps: int = 25, cam_height: int = 224):
        import av

        self.path = path
        self.fps = max(1, int(fps))
        self.cam_h = cam_height
        self.hud_h = 44
        self._container = av.open(str(path), mode="w")
        self._stream = self._container.add_stream("libx264", rate=self.fps)
        self._stream.pix_fmt = "yuv420p"
        self._stream.options = {"crf": "23", "preset": "veryfast"}
        self._sized = False

    def _to_rgb_uint8(self, raw: Any) -> np.ndarray:
        t = torch.as_tensor(raw)
        if t.ndim == 4:
            t = t[0]
        if t.ndim == 3 and t.shape[0] in (3, 4) and t.shape[-1] not in (3, 4):
            t = t[:3].permute(1, 2, 0)
        elif t.ndim == 3 and t.shape[-1] == 4:
            t = t[..., :3]
        arr = t.detach().cpu().numpy()
        if arr.dtype != np.uint8:
            if arr.max() <= 1.5:
                arr = arr * 255.0
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    def write(self, obs: dict[str, Any], obs_keys: dict[str, str], hud_line1: str, hud_line2: str = "") -> None:
        import av
        from PIL import Image, ImageDraw

        flat = flat_obs(obs)
        cam_order = [
            "observation.images.first_person_camera_rgb",
            "observation.images.left_hand_camera_rgb",
            "observation.images.right_hand_camera_rgb",
        ]
        panels = []
        for feat in cam_order:
            if feat not in obs_keys:
                continue
            try:
                rgb = self._to_rgb_uint8(flat[find_key(flat, obs_keys[feat])])
            except KeyError:
                continue
            im = Image.fromarray(rgb)
            new_w = max(2, int(round(im.width * (self.cam_h / im.height))))
            panels.append(im.resize((new_w, self.cam_h), Image.BILINEAR))
        if not panels:
            return

        total_w = sum(p.width for p in panels)
        total_w += total_w % 2  # libx264 yuv420p requires even width & height
        total_h = self.cam_h + self.hud_h
        total_h += total_h % 2

        canvas = Image.new("RGB", (total_w, total_h), (18, 18, 22))
        x = 0
        for p in panels:
            canvas.paste(p, (x, self.hud_h))
            x += p.width

        draw = ImageDraw.Draw(canvas)
        draw.text((8, 4), hud_line1, fill=(245, 245, 245))
        if hud_line2:
            draw.text((8, 22), hud_line2, fill=(140, 235, 165))

        if not self._sized:
            self._stream.width = total_w
            self._stream.height = total_h
            self._sized = True

        frame = av.VideoFrame.from_ndarray(np.asarray(canvas), format="rgb24")
        for packet in self._stream.encode(frame):
            self._container.mux(packet)

    def close(self) -> None:
        if self._sized:
            for packet in self._stream.encode():
                self._container.mux(packet)
        self._container.close()


# ----------------------------------------------------------------------------- Done memory
LINEAR_START = [0, 1, 2, 3]   # open, take out, pack, pick up sponge: always in this order, before wiping
WIPES = [4, 5, 6, 7, 8]       # any order
INSTALL, CLOSE = 9, 10


class DoneTracker:
    """'Done' memory at eval: training's update_done rule, with hysteresis on subtask switches.

    Hysteresis: a switch to a new subtask counts once it wins `votes` of the last 2*votes-1 re-plans
    (3 of 5 by default), so a single wrong guess can't switch, and one blip can't cancel a real switch.
    Implied steps: the fixed-order subtasks before the current one are marked done too (packing means the
    lid was opened and the part taken out). Wipe faces are never implied: their order varies.
    """

    def __init__(self, votes: int = 3):
        self.k = max(1, int(votes))
        self.window: deque = deque(maxlen=2 * self.k - 1)
        # every training episode (899 of 899) starts in 'open the lid' with nothing done, so start there too:
        # then even the first switch needs `votes` agreeing re-plans, and one bad first guess can't fill Done
        self.current: int = LINEAR_START[0]
        self.done: list[int] = []

    def _implied(self, cur: int) -> list[int]:
        if cur in LINEAR_START:
            return LINEAR_START[: LINEAR_START.index(cur)]
        return LINEAR_START + ([INSTALL] if cur == CLOSE else [])

    def _is_allowed_transition(self, cur: int, pred: int) -> bool:
        """Prevent catastrophic jumps (e.g. open_the_lid -> wipe_wall_X+) without risking deadlock."""
        if pred == cur or pred in self.done:
            return False
        if cur in LINEAR_START:
            idx = LINEAR_START.index(cur)
            if idx + 1 < len(LINEAR_START):
                return pred == LINEAR_START[idx + 1]
            # From pick up the sponge (3), can enter any wipe face (4..8)
            return pred in WIPES
        if cur in WIPES:
            if pred in WIPES:
                return True
            if pred == INSTALL:
                # Allow install once >=4 wipe faces (including cur) have been visited, so a fast face can't deadlock
                visited_wipes = (set(self.done) | {cur}) & set(WIPES)
                return len(visited_wipes) >= 4
            return False
        if cur == INSTALL:
            return pred == CLOSE
        return False

    def update(self, pred: int) -> bool:
        """Feed one prediction. Returns True when a switch is confirmed."""
        from lerobot_policy_pi05_subtask.subtasks import update_done

        self.window.append(pred)
        if not self._is_allowed_transition(self.current, pred) or self.window.count(pred) < self.k:
            return False
        self.done = update_done(self.done, self.current, pred)
        self.current = pred
        self.window.clear()
        # same order as training's Done list: fixed-order start, then wipes as they happened, then install
        have = set(self.done) | set(self._implied(self.current))
        self.done = ([i for i in LINEAR_START if i in have] + [i for i in self.done if i in WIPES]
                     + ([INSTALL] if INSTALL in have else []))
        return True


PRECISION_SUBTASKS = {0, 3, 9}  # open the lid, pick up the sponge, install the new part


# ----------------------------------------------------------------------------- main loop
def run_episode(env, policy, pre, post, cfg, ep: int, log_dir: Path, device,
                adapters: SubtaskAdapters | None = None,
                record_video: bool = False, video_stride: int = 2,
                gripper_threshold: float = 0.35, precision_steps: int | None = 8,
                stall_recover: bool = True) -> None:
    from lerobot_policy_pi05_subtask.subtasks import SUBTASKS, make_task_string

    m = cfg["model"]
    is_subtask = m["policy_type"] == "pi05_subtask"
    snap = bool(m.get("snap_grippers", True))
    stall_window = int(cfg.get("stall", {}).get("window_steps", 150))
    stall_eps = float(cfg.get("stall", {}).get("joint_eps", 0.005))
    repeat = max(1, int(m.get("action_repeat", 1)))   # sim steps per policy action (see deploy.yaml)

    policy.reset()
    tracker = DoneTracker(m.get("hysteresis", 3))
    if is_subtask:
        print(f"[ep {ep}]    0.0s  start: {SUBTASKS[tracker.current]}")
    queue: deque = deque()
    last_adapter = None
    arm_hist: deque = deque(maxlen=stall_window)
    obs, _ = env.reset()
    state_idx = state_subset(policy, cfg["obs_keys"], obs)
    step = 0
    action_idx = 0
    last_pred = SUBTASKS[tracker.current] if is_subtask else m["policy_type"]
    last_rgrip_min = 1.0
    just_unstalled = False
    t_ep = time.time()
    log_path = log_dir / f"ep{ep:02d}.csv"
    video_path = log_dir / f"ep{ep:02d}.mp4"
    recorder = EpisodeVideoRecorder(video_path, fps=max(1, int(round(1.0 / (SIM_STEP_S * repeat * max(1, video_stride)))))) if record_video else None
    cur_adapter = "-"
    try:
        with open(log_path, "w", newline="") as fh:
            log = csv.writer(fh)
            log.writerow(["sim_step", "sim_time_s", "predicted", "confirmed", "done", "infer_ms", "gpu_mem_gb", "adapter", "raw_rgrip_min"])
            fh.flush()
            while True:
                if not queue:
                    task = (make_task_string(m["task"], tracker.done, None) if is_subtask else m["task"])
                    frame = build_frame(obs, cfg["obs_keys"], policy, state_idx, task)
                    t0 = time.time()
                    used = ""
                    with torch.inference_mode():
                        batch = pre(frame)
                    if adapters is not None:  # plain checkpoint picks the subtask, its adapter (if any) acts
                        chunk, p, switched, used = adapters.plan(policy, batch, tracker)
                        cur_adapter = used
                        if used != last_adapter:
                            print(f"[ep {ep}] {step * SIM_STEP_S:6.1f}s  actions from "
                                  f"{'adapter ' + used + ' (' + adapters.names[used] + ')' if used != '-' else 'the plain checkpoint'}")
                            last_adapter = used
                    else:
                        with torch.inference_mode():
                            chunk = policy.predict_action_chunk(batch)
                        p = int(policy.last_subtask[0]) if is_subtask else None
                        switched = tracker.update(p) if is_subtask else False
                    # Dynamic chunk length: tighter closed-loop control for grasping & disk insertion
                    n_exec = int(policy.config.n_action_steps)
                    if is_subtask and precision_steps and tracker.current in PRECISION_SUBTASKS:
                        n_exec = min(n_exec, int(precision_steps))
                    with torch.inference_mode():
                        chunk = post(chunk[:, :n_exec])
                    ms = (time.time() - t0) * 1000
                    chunk_np = np.asarray(chunk[0].detach().float().cpu())
                    last_rgrip_min = float(chunk_np[:, 15].min()) if chunk_np.shape[-1] > 15 else 1.0
                    queue.extend(chunk_np)
                    mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
                    pred = conf = ""
                    if is_subtask:
                        if switched:
                            print(f"[ep {ep}] {step * SIM_STEP_S:6.1f}s  -> {SUBTASKS[tracker.current]}  "
                                  f"(done: {', '.join(SUBTASKS[i] for i in tracker.done)})")
                        pred, conf = SUBTASKS[p], SUBTASKS[tracker.current]
                        last_pred = pred
                    log.writerow([step, f"{step * SIM_STEP_S:.1f}", pred, conf, "|".join(SUBTASKS[i] for i in tracker.done),
                                  f"{ms:.0f}", f"{mem:.2f}", used, f"{last_rgrip_min:.3f}"])
                    fh.flush()

                if recorder is not None and (action_idx % max(1, video_stride) == 0):
                    cur_txt = SUBTASKS[tracker.current] if is_subtask else m["policy_type"]
                    done_txt = ", ".join(SUBTASKS[i] for i in tracker.done) if is_subtask else "-"
                    ad_txt = f" | lora: {cur_adapter}" if adapters is not None else ""
                    recorder.write(
                        obs,
                        cfg["obs_keys"],
                        f"ep {ep:02d} | t={step * SIM_STEP_S:5.1f}s | cur: {cur_txt} | rgrip={last_rgrip_min:+.2f}{ad_txt}",
                        f"pred: {last_pred} | done: {done_txt or 'nothing'}",
                    )

                action = fix_action(queue.popleft(), snap, right_gripper_threshold=gripper_threshold)
                if just_unstalled:
                    # Mild positional perturbation on right/left EEF xyz (0:3, 7:10) to escape handle/rim snags
                    action[0:3] += np.random.normal(0.0, 0.008, size=3).astype(np.float32)
                    action[7:10] += np.random.normal(0.0, 0.008, size=3).astype(np.float32)
                    just_unstalled = False
                action_idx += 1
                for _ in range(repeat):
                    obs, terminated, truncated = env.step(action[None])
                    step += 1
                    if bool(np.asarray(terminated).any()) or bool(np.asarray(truncated).any()):
                        break

                st = torch.as_tensor(flat_obs(obs)[find_key(flat_obs(obs), cfg["obs_keys"]["observation.state"])]).reshape(-1)
                arm = (st[STATE_IDX_16[:ARM_STATE_DIMS]] if st.shape[0] == 77 else st[:ARM_STATE_DIMS]).numpy()
                arm_hist.append(arm)
                if len(arm_hist) == stall_window and np.abs(arm_hist[-1] - arm_hist[0]).max() < stall_eps:
                    if stall_recover:
                        print(f"[ep {ep}] {step * SIM_STEP_S:6.1f}s  stall detected -> flushing queue & re-planning")
                        queue.clear()
                        just_unstalled = True
                    else:
                        print(f"[ep {ep}] {step * SIM_STEP_S:6.1f}s  arms still for {stall_window * repeat * SIM_STEP_S:.0f}s (logged only)")
                    arm_hist.clear()

                if bool(np.asarray(terminated).any()) or bool(np.asarray(truncated).any()):
                    how = "terminated (task finished)" if bool(np.asarray(terminated).any()) else "truncated (900 s timeout)"
                    print(f"[ep {ep}] ended at {step * SIM_STEP_S:.0f}s sim time, {time.time() - t_ep:.0f}s wall time: {how}")
                    break
    finally:
        if recorder is not None:
            recorder.close()
            print(f"[ep {ep}] video: {video_path}")
    print(f"[ep {ep}] log: {log_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "sim" / "deploy.yaml"))
    ap.add_argument("--policy-type", choices=["pi05_subtask", "pi05", "act"], help="overrides deploy.yaml")
    ap.add_argument("--checkpoint", help="local folder or hf://org/repo/subfolder (overrides deploy.yaml)")
    ap.add_argument("--episodes", type=int, help="number of episodes (overrides deploy.yaml)")
    ap.add_argument("--n-action-steps", type=int, help="actions per re-plan (overrides deploy.yaml; 0 = the checkpoint's own)")
    ap.add_argument("--run-name", default=time.strftime("%Y%m%d-%H%M%S"), help="log folder name")
    ap.add_argument("--record-video", action="store_true", help="save 3-cam HUD MP4 per episode in sim/eval_result/<run>/")
    ap.add_argument("--video-stride", type=int, default=2, help="record 1 frame every N policy actions (default 2 -> ~25 fps)")
    ap.add_argument("--gripper-threshold", type=float, default=0.35,
                    help="values < threshold snap to -1 (close); raise (e.g. 0.5) if gripper hesitates to close on handle")
    ap.add_argument("--precision-steps", type=int, default=8,
                    help="max actions per re-plan during high-precision subtasks (open lid, pick sponge, install disk); 0 disables")
    ap.add_argument("--no-stall-recover", action="store_true", help="disable active queue-flush + perturbation on stall")
    ap.add_argument("--adapter", action="append", default=[], metavar="SUBTASK=PATH",
                    help="per-subtask LoRA adapter, e.g. 'open the lid=hf://.../pretrained_model' (repeatable; "
                         "replaces deploy.yaml's model.adapters). --checkpoint must be the plain checkpoint it was trained on")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    m = cfg["model"]
    if args.policy_type:
        m["policy_type"] = args.policy_type
    if args.n_action_steps is not None:
        m["n_action_steps"] = args.n_action_steps or None
    ckpt = resolve_checkpoint(args.checkpoint or m["checkpoint"])
    episodes = args.episodes or int(cfg.get("episodes", 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_dir = REPO / "sim" / "eval_result" / args.run_name
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"[policy] loading {m['policy_type']} from {ckpt} on {device}")
    policy, pre, post = load_policy(m["policy_type"], ckpt, device, m.get("n_action_steps"), m.get("lora_base"))
    adapters = dict(a.split("=", 1) for a in args.adapter) if args.adapter else (m.get("adapters") or {})
    subtask_adapters = None
    if adapters:
        if m["policy_type"] != "pi05_subtask":
            raise SystemExit("adapters need policy_type pi05_subtask")
        if (ckpt / "adapter_config.json").exists():
            raise SystemExit("with adapters, --checkpoint must be the plain (full) checkpoint they were trained on")
        subtask_adapters = SubtaskAdapters(policy, adapters, ckpt)
        policy.to(device).eval()
    print(f"[policy] chunk {policy.config.chunk_size}, executing {policy.config.n_action_steps} actions per re-plan, "
          f"each held for {max(1, int(m.get('action_repeat', 1)))} sim step(s)")

    ipc = cfg["ipc"]
    host, port = ipc["host"], int(ipc["port"])
    print(f"[policy] connecting IPC to {host}:{port}...", flush=True)
    try:
        env = RemoteEnv.make(address=(host, port), authkey=str(ipc["authkey"]).encode())
    except OSError as e:
        raise SystemExit(
            f"[policy] ERROR: could not connect to sim at {host}:{port} ({e}).\n"
            "Start/restart Tab 1 with: export DISPLAY=:0 && bash sim/run_sim.sh\n"
            "and wait until Tab 1 says 'Waiting for connection'."
        ) from e
    try:
        print("[policy] connected! Calling env.attach() (first attach takes ~30-90s while Isaac Sim loads the scene)...", flush=True)
        meta = env.attach(full_env_cfg(cfg["env_cfg"]))
        print(f"[policy] attached: {meta}", flush=True)
        if 20 not in (env.accepted_action_dims or []):
            raise RuntimeError(f"the sim does not accept 20-dim actions: {env.accepted_action_dims}")
        for ep in range(1, episodes + 1):
            run_episode(env, policy, pre, post, cfg, ep, log_dir, device, subtask_adapters,
                        record_video=args.record_video, video_stride=args.video_stride,
                        gripper_threshold=args.gripper_threshold,
                        precision_steps=(args.precision_steps or None),
                        stall_recover=not args.no_stall_recover)
        return 0
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        try:
            env.close()
            print("[policy] closed the connection; the sim writes sim/eval_result/chamber_service_metrics.json")
        except Exception as e:  # noqa: BLE001
            print(f"[policy] warning while closing: {e}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
