"""Build-time helper for the submission image (sim/Dockerfile): put one checkpoint, and everything it needs to
load with no internet, into the image. Not used at run time.

    bake    copy the checkpoint to --out, from hf://<org>/<repo>/<subfolder> (private repos need the HF token)
            or, with --checkpoint local, from --local-dir. For pi0.5 also cache the PaliGemma tokenizer (gated,
            needs the token) in $HF_HOME, and for a LoRA checkpoint the lerobot/pi05_base weights.
    verify  run with HF_HUB_OFFLINE=1: load the config and the saved pre/post-processors, and run them on a
            dummy frame (normalisation, prompt, tokenizer). The weights are checked when sim/policy_server.py
            loads them: it refuses a model whose weights did not all load.

The HF token comes from the BuildKit secret /run/secrets/hf_token, else from HF_TOKEN.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

SIM = Path(__file__).resolve().parent
PI05_TYPES = ("pi05", "pi05_subtask")
TOKENIZER = "google/paligemma-3b-pt-224"   # used by LeRobot's pi05 and by our plugin
LORA_BASE = "lerobot/pi05_base"            # sim/policy_server.py's default base for LoRA checkpoints


def hf_token() -> str | None:
    secret = Path("/run/secrets/hf_token")
    if secret.is_file() and secret.read_text().strip():
        return secret.read_text().strip()
    return os.environ.get("HF_TOKEN") or None


def bake(args) -> int:
    from huggingface_hub import snapshot_download

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    token = hf_token()
    if args.checkpoint == "local":
        src = Path(args.local_dir)
        if not (src / "config.json").is_file():
            sys.exit(f"--checkpoint local, but {src} has no config.json")
        shutil.copytree(src, out)
    elif args.checkpoint.startswith("hf://"):
        org, repo, *sub = args.checkpoint[len("hf://"):].split("/")
        sub = "/".join(sub)
        with tempfile.TemporaryDirectory() as tmp:
            snapshot_download(f"{org}/{repo}", allow_patterns=[f"{sub}/*"], local_dir=tmp, token=token)
            if not (Path(tmp) / sub / "config.json").is_file():
                sys.exit(f"no config.json at {args.checkpoint}: wrong path?")
            shutil.copytree(Path(tmp) / sub, out, ignore=shutil.ignore_patterns(".cache"))
    else:
        sys.exit(f"--checkpoint must be hf://<org>/<repo>/<subfolder> or local, got {args.checkpoint!r}")
    print(f"[bake] {args.checkpoint} -> {out}: {sorted(p.name for p in out.iterdir())}")

    if args.policy_type in PI05_TYPES:
        from transformers import AutoTokenizer

        AutoTokenizer.from_pretrained(TOKENIZER, token=token)   # gated: accept the licence on HF first
        print(f"[bake] tokenizer {TOKENIZER} cached in {os.environ.get('HF_HOME', '~/.cache/huggingface')}")
        if (out / "adapter_config.json").is_file():
            snapshot_download(LORA_BASE, token=token)
            print(f"[bake] LoRA checkpoint: base weights {LORA_BASE} cached")
    return 0


def verify(args) -> int:
    import torch
    import yaml

    sys.path.insert(0, str(SIM))
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from policy_server import policy_class

    out = Path(args.out)
    policy_class(args.policy_type)   # imports our plugin, so its config and processor steps are registered
    cfg = PreTrainedConfig.from_pretrained(out)
    if cfg.type != args.policy_type:
        sys.exit(f"the checkpoint is a {cfg.type!r} policy, but the image was built for {args.policy_type!r}")
    weights = "adapter_model.safetensors" if (out / "adapter_config.json").is_file() else "model.safetensors"
    if not (out / weights).is_file():
        sys.exit(f"no {weights} in {out}")
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(out),
                                         preprocessor_overrides={"device_processor": {"device": "cpu"}})

    # a frame like the one sim/policy_server.py builds: images (3, H, W) in [0, 1], state, prompt
    task = yaml.safe_load((SIM / "deploy.yaml").read_text())["model"]["task"]
    if args.policy_type == "pi05_subtask":
        from lerobot_policy_pi05_subtask.subtasks import make_task_string
        task = make_task_string(task, [], None)
    frame = {k: torch.rand(tuple(ft.shape)) for k, ft in cfg.input_features.items()}
    frame["task"] = task
    batch = pre(frame)
    for k, v in batch.items():
        if hasattr(v, "shape"):
            print(f"[verify] {k}: {tuple(v.shape)} {v.dtype}")
    n_act = cfg.output_features["action"].shape[0]
    action = post(torch.zeros(1, 2, n_act))
    print(f"[verify] postprocessor: action {tuple(action.shape)}")
    if args.policy_type in PI05_TYPES:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(TOKENIZER)
        print(f"[verify] tokenizer {TOKENIZER} loads offline ({len(tok)} tokens)")
        if args.policy_type == "pi05_subtask":
            from lerobot_policy_pi05_subtask.subtasks import SUBTASKS
            print(f"[verify] the {len(SUBTASKS)} subtask names tokenize offline: "
                  f"{[len(tok(s, add_special_tokens=False)['input_ids']) for s in SUBTASKS]} tokens")
    print(f"[verify] OK: {cfg.type} checkpoint in {out} loads offline ({weights}: "
          f"{(out / weights).stat().st_size / 1e9:.2f} GB)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bake")
    b.add_argument("--checkpoint", required=True, help="hf://<org>/<repo>/<subfolder>, or local")
    b.add_argument("--local-dir", default="/mnt/checkpoint_dir", help="the folder used with --checkpoint local")
    v = sub.add_parser("verify")
    for p in (b, v):
        p.add_argument("--policy-type", required=True, choices=["pi05_subtask", "pi05", "act"])
        p.add_argument("--out", default="/opt/ckpt")
    args = ap.parse_args()
    return bake(args) if args.cmd == "bake" else verify(args)


if __name__ == "__main__":
    sys.exit(main())
