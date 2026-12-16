"""Config for pi05_subtask: pi0.5 + subtask-text prediction (cross-entropy on the subtask tokens)."""

from __future__ import annotations

from dataclasses import dataclass

from lerobot.configs import PreTrainedConfig
from lerobot.policies.pi05.configuration_pi05 import PI05Config


@PreTrainedConfig.register_subclass("pi05_subtask")
@dataclass
class PI05SubtaskConfig(PI05Config):
    # weight of the subtask-text loss relative to the flow-matching action loss
    subtask_loss_weight: float = 0.5
    # prompt now also holds the 'Done' memory and the subtask
    tokenizer_max_length: int = 256
    # LoRA: also adapt the VLM language layers (needed to learn to write subtasks)
    lora_vlm: bool = True
    # training only: chance that a sample's 'Done' memory gets one item dropped or added
    # (stored in the preprocessor config; rebuild the base folder to change it)
    done_noise_p: float = 0.12
