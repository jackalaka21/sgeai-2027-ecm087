"""Make a local 'pretrained' folder for pi05_subtask: lerobot/pi05_base weights + pi05_subtask processors.

lerobot-train loads the pre/post-processors from --policy.pretrained_path. Pointing it at
lerobot/pi05_base would bring pi05's own tokenizer step (no Done memory, no subtask targets), so we
point it at this folder instead: same weights (symlinked), our config.json and processor files.

    python training/pi05_finetune/make_pi05_subtask_base.py --out /workspace/pi05_subtask_base
    lerobot-train --policy.type=pi05_subtask --policy.pretrained_path=/workspace/pi05_subtask_base ...
"""

from __future__ import annotations

import argparse
import dataclasses
import os
from pathlib import Path

from huggingface_hub import snapshot_download
from lerobot.configs import PreTrainedConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot_policy_pi05_subtask.configuration_pi05_subtask import PI05SubtaskConfig
from lerobot_policy_pi05_subtask.processor_pi05_subtask import make_pi05_subtask_pre_post_processors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", default="lerobot/pi05_base")
    args = ap.parse_args()

    src = Path(args.base) if Path(args.base).is_dir() else Path(snapshot_download(args.base))
    args.out.mkdir(parents=True, exist_ok=True)
    for f in src.glob("*.safetensors"):
        if not f.name.startswith("policy_"):  # weights only; processor state files are ours
            dst = args.out / f.name
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            os.symlink(f.resolve(), dst)

    base_cfg = PreTrainedConfig.from_pretrained(src)
    kw = {f.name: getattr(base_cfg, f.name) for f in dataclasses.fields(PI05Config) if f.init and hasattr(base_cfg, f.name)}
    kw.pop("tokenizer_max_length", None)  # ours is longer (Done memory + subtask)
    cfg = PI05SubtaskConfig(**kw)
    cfg._save_pretrained(args.out)  # noqa: SLF001
    pre, post = make_pi05_subtask_pre_post_processors(cfg, dataset_stats=None)
    pre.save_pretrained(args.out)
    post.save_pretrained(args.out)
    print("wrote", args.out, sorted(p.name for p in args.out.iterdir()))


if __name__ == "__main__":
    main()
