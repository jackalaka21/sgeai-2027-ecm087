"""Pre/post-processors for pi05_subtask.

Same as pi05's, except that the two text steps (state discretisation + tokenizer) are replaced by
one step that builds

    prompt  = "Task: <task>. Done: <done>, State: <256-bin state>;\nSubtask: "
    target  = "<subtask>;\nAction: "                       (training only)

and outputs, next to the usual tokens / attention mask:
    observation.language.subtask_ar_mask    1 on target tokens (causal), 0 elsewhere (bidirectional prefix)
    observation.language.subtask_loss_mask  True on target tokens (cross-entropy targets)
At inference (empty subtask) only the prompt is tokenised; the policy appends the subtask itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from lerobot.configs import PipelineFeatureType, PolicyFeature
from lerobot.lerobot_types import EnvTransition, TransitionKey
from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RelativeActionsProcessorStep,
    make_default_policy_processor_steps,
    make_policy_processor_pipelines,
)
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

from .configuration_pi05_subtask import PI05SubtaskConfig
from .subtasks import SUBTASKS, TARGET_SUFFIX, corrupt_done, parse_done, parse_task_string

OBS_SUBTASK_AR_MASK = "observation.language.subtask_ar_mask"
OBS_SUBTASK_LOSS_MASK = "observation.language.subtask_loss_mask"
TOKENIZER_NAME = "google/paligemma-3b-pt-224"


def build_prompt(
    task_string: str, state_bins: np.ndarray, done_noise_p: float = 0.0, rng: np.random.Generator | None = None
) -> tuple[str, str | None]:
    task, done, subtask = parse_task_string(task_string)
    # Done-memory noise only on training samples (they carry a target subtask); never at eval
    if subtask is not None and done_noise_p > 0 and rng is not None and rng.random() < done_noise_p:
        done = ", ".join(SUBTASKS[i] for i in corrupt_done(parse_done(done), rng))
    task = task.strip().replace("_", " ").replace("\n", " ")
    state_str = " ".join(map(str, state_bins))
    prompt = f"Task: {task}. Done: {done or 'nothing'}, State: {state_str};\nSubtask: "
    return prompt, (None if subtask is None else subtask + TARGET_SUFFIX)


@ProcessorStepRegistry.register(name="pi05_subtask_tokenizer_step")
@dataclass
class Pi05SubtaskTokenizerStep(ProcessorStep):
    max_length: int = 256
    tokenizer_name: str = TOKENIZER_NAME
    task_key: str = "task"
    done_noise_p: float = 0.0
    _tok: Any = field(default=None, init=False, repr=False)
    _rng: Any = field(default_factory=np.random.default_rng, init=False, repr=False)

    @property
    def tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.tokenizer_name)
        return self._tok

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()
        obs = dict(transition.get(TransitionKey.OBSERVATION) or {})
        state = obs.get(OBS_STATE)
        if state is None:
            raise ValueError("State is required for pi05_subtask")
        tasks = (transition.get(TransitionKey.COMPLEMENTARY_DATA) or {}).get(self.task_key)
        if tasks is None:
            raise ValueError("No task found in complementary data")
        if isinstance(tasks, str):
            tasks = [tasks]

        # state is already normalised to [-1, 1]; 256 bins as in openpi / pi05
        bins = np.digitize(state.detach().cpu().float().numpy(), bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1

        B, L = len(tasks), self.max_length
        pad_id = self.tokenizer.pad_token_id or 0
        ids = torch.full((B, L), pad_id, dtype=torch.long)
        att = torch.zeros((B, L), dtype=torch.bool)
        ar = torch.zeros((B, L), dtype=torch.long)
        loss = torch.zeros((B, L), dtype=torch.bool)
        for i, t in enumerate(tasks):
            prompt, target = build_prompt(t, bins[i], self.done_noise_p, self._rng)
            p = self.tokenizer(prompt, add_special_tokens=True)["input_ids"]
            q = self.tokenizer(target, add_special_tokens=False)["input_ids"] if target else []
            if len(p) + len(q) > L:
                raise ValueError(f"prompt too long ({len(p)}+{len(q)} > {L}); raise tokenizer_max_length")
            ids[i, : len(p)] = torch.tensor(p)
            att[i, : len(p) + len(q)] = True
            if q:
                ids[i, len(p): len(p) + len(q)] = torch.tensor(q)
                ar[i, len(p): len(p) + len(q)] = 1
                loss[i, len(p): len(p) + len(q)] = True

        dev = state.device
        obs[OBS_LANGUAGE_TOKENS] = ids.to(dev)
        obs[OBS_LANGUAGE_ATTENTION_MASK] = att.to(dev)
        obs[OBS_SUBTASK_AR_MASK] = ar.to(dev)
        obs[OBS_SUBTASK_LOSS_MASK] = loss.to(dev)
        transition[TransitionKey.OBSERVATION] = obs
        return transition

    def get_config(self) -> dict[str, Any]:
        return {"max_length": self.max_length, "tokenizer_name": self.tokenizer_name, "task_key": self.task_key,
                "done_noise_p": self.done_noise_p}

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


def make_pi05_subtask_pre_post_processors(
    config: PI05SubtaskConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
) -> tuple[PolicyProcessorPipeline[dict[str, Any], dict[str, Any]], PolicyProcessorPipeline[PolicyAction, PolicyAction]]:
    relative_step = RelativeActionsProcessorStep(
        enabled=config.use_relative_actions,
        exclude_joints=getattr(config, "relative_exclude_joints", []),
        action_names=getattr(config, "action_feature_names", None),
    )
    steps = make_default_policy_processor_steps(config, dataset_stats)
    input_steps: list[ProcessorStep] = [
        steps.rename_observations,
        steps.add_batch_dim,
        relative_step,
        steps.normalize,  # must come before the tokenizer step (state discretisation expects [-1, 1])
        Pi05SubtaskTokenizerStep(max_length=config.tokenizer_max_length, done_noise_p=config.done_noise_p),
        steps.to_device,
    ]
    output_steps: list[ProcessorStep] = [
        steps.unnormalize,
        AbsoluteActionsProcessorStep(enabled=config.use_relative_actions, relative_step=relative_step),
        steps.to_cpu,
    ]
    return make_policy_processor_pipelines(input_steps=input_steps, output_steps=output_steps)
