"""pi05_subtask: pi0.5 that writes its current subtask before acting (pi0.5 paper's high-level inference).

Training, one forward pass, two losses:
    [images][Task .. Done .. State ..;\nSubtask: ][<subtask>;\nAction: ][50 noisy actions]
     bidirectional prefix                         causal, CE loss        flow-matching loss
    The action tokens attend to the ground-truth subtask (teacher forcing).

Inference, per action chunk:
    1. Score every subtask in the fixed vocabulary (sum of token log-probs, KV-cached prefix) and pick
       the best: constrained decoding, so the output is always a valid subtask.
    2. Append it to the prompt and sample actions as pi05 does.
    `policy.last_subtask` holds the choice; the server uses it to update the 'Done' memory.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from lerobot.policies.common.vla_utils import clone_past_key_values, make_att_2d_masks, prepare_attention_masks_4d
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, PI05Pytorch
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from .configuration_pi05_subtask import PI05SubtaskConfig
from .processor_pi05_subtask import OBS_SUBTASK_AR_MASK, OBS_SUBTASK_LOSS_MASK, TOKENIZER_NAME
from .subtasks import SUBTASKS, TARGET_SUFFIX


class PI05SubtaskPytorch(PI05Pytorch):
    _pending_lang_ar: Tensor | None = None  # set around sample_actions (parent calls embed_prefix itself)

    def embed_prefix(self, images, img_masks, tokens, masks, lang_ar: Tensor | None = None):
        embs, pad_masks, att_masks = super().embed_prefix(images, img_masks, tokens, masks)
        if lang_ar is None:
            lang_ar = self._pending_lang_ar
        if lang_ar is not None:
            att_masks = att_masks.clone()
            att_masks[:, -tokens.shape[1]:] = lang_ar.to(device=att_masks.device, dtype=att_masks.dtype)
        return embs, pad_masks, att_masks

    def token_logits(self, hidden: Tensor) -> Tensor:
        """Gemma's output head is tied to the input embedding."""
        w = self.paligemma_with_expert.paligemma.model.language_model.get_input_embeddings().weight
        return F.linear(hidden.to(w.dtype), w).float()

    def forward(self, images, img_masks, tokens, masks, actions, noise, time, lang_ar=None, loss_mask=None):
        """Returns (per-element flow-matching loss [B, chunk, max_action_dim], subtask cross-entropy scalar)."""
        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, tokens, masks, lang_ar)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(x_t, time)
        if self.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks.to(suffix_att_masks.dtype), suffix_att_masks], dim=1)
        att_2d_masks_4d = prepare_attention_masks_4d(make_att_2d_masks(pad_masks, att_masks))
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (prefix_out, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return prefix_out, suffix_out

        prefix_out, suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )
        suffix_out = suffix_out[:, -self.config.chunk_size:].to(dtype=torch.float32)
        v_t = self._apply_checkpoint(self.action_out_proj, suffix_out)
        flow = F.mse_loss(u_t, v_t, reduction="none")

        ce = torch.zeros((), device=flow.device)
        if loss_mask is not None and loss_mask.any():
            n = tokens.shape[1]
            lang_out = prefix_out[:, -n:]
            m = loss_mask[:, 1:].bool()  # token j is predicted from the hidden state at j-1
            logits = self.token_logits(lang_out[:, :-1][m])
            ce = F.cross_entropy(logits, tokens[:, 1:][m])
        return flow, ce

    @torch.no_grad()
    def score_subtasks(self, images, img_masks, tokens, masks, cand_ids: list[list[int]]) -> Tensor:
        """Sum of log-probs of each candidate continuation after the prompt -> [B, n_candidates]."""
        prefix_embs, prefix_pad, prefix_att = self.embed_prefix(images, img_masks, tokens, masks)
        dtype = self.paligemma_with_expert.paligemma.model.language_model.layers[0].self_attn.q_proj.weight.dtype
        prefix_embs = prefix_embs.to(dtype)
        att4d = prepare_attention_masks_4d(make_att_2d_masks(prefix_pad, prefix_att))
        pos = torch.cumsum(prefix_pad, dim=1) - 1
        self.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        (prefix_out, _), kv = self.paligemma_with_expert.forward(
            attention_mask=att4d, position_ids=pos, past_key_values=None,
            inputs_embeds=[prefix_embs, None], use_cache=True,
        )
        B, P = prefix_pad.shape
        dev = prefix_pad.device
        last = (prefix_pad.long() * torch.arange(P, device=dev)).argmax(dim=1)  # last valid prefix position
        h_last = prefix_out[torch.arange(B, device=dev), last]
        n_valid = prefix_pad.sum(dim=1)

        scores = torch.zeros(B, len(cand_ids), device=dev)
        for c, ids in enumerate(cand_ids):
            k = len(ids)
            t = torch.tensor(ids, device=dev)[None].expand(B, k)
            emb = self.paligemma_with_expert.embed_language_tokens(t).to(dtype)
            full = torch.cat([prefix_pad[:, None, :].expand(B, k, P),
                              torch.tril(torch.ones(k, k, dtype=torch.bool, device=dev))[None].expand(B, k, k)], dim=2)
            (out, _), _ = self.paligemma_with_expert.forward(
                attention_mask=prepare_attention_masks_4d(full),
                position_ids=n_valid[:, None] + torch.arange(k, device=dev)[None],
                past_key_values=clone_past_key_values(kv),
                inputs_embeds=[emb, None], use_cache=False,
            )
            hs = torch.cat([h_last[:, None], out[:, :-1]], dim=1)
            lp = torch.log_softmax(self.token_logits(hs), dim=-1).gather(-1, t[..., None]).squeeze(-1)
            scores[:, c] = lp.sum(dim=1)
        return scores


class PI05SubtaskPolicy(PI05Policy):
    config_class = PI05SubtaskConfig
    name = "pi05_subtask"

    def __init__(self, config: PI05SubtaskConfig, **kwargs):
        PreTrainedPolicy.__init__(self, config)
        config.validate_features()
        self.config = config
        self.init_rtc_processor()
        self.model = PI05SubtaskPytorch(config, rtc_processor=self.rtc_processor)
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.model.to(config.device)
        self._cand_ids: list[list[int]] | None = None
        self.last_subtask: list[int] | None = None
        self.reset()

    # ---------------- training ----------------
    def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict]:
        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        actions = self.prepare_action(batch)
        noise = self.model.sample_noise(actions.shape, actions.device)
        time = self.model.sample_time(actions.shape[0], actions.device)
        flow, ce = self.model.forward(images, img_masks, tokens, masks, actions, noise, time,
                                      lang_ar=batch.get(OBS_SUBTASK_AR_MASK), loss_mask=batch.get(OBS_SUBTASK_LOSS_MASK))
        flow = flow[:, :, : self.config.output_features[ACTION].shape[0]]
        w = self.config.subtask_loss_weight
        loss_dict = {
            "loss_per_dim": flow.mean(dim=[0, 1]).detach().cpu().numpy().tolist(),
            "action_loss": flow.mean().item(),
            "subtask_loss": ce.item(),
        }
        if reduction == "none":
            per_sample = flow.mean(dim=(1, 2)) + w * ce
            loss_dict["loss"] = per_sample.mean().item()
            return per_sample, loss_dict
        loss = flow.mean() + w * ce
        loss_dict["loss"] = loss.item()
        return loss, loss_dict

    def _get_default_peft_targets(self) -> dict[str, any]:
        d = super()._get_default_peft_targets()
        if self.config.lora_vlm:
            vlm = r".*\.paligemma\.model\.language_model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj"
            d["target_modules"] = rf"({d['target_modules']}|{vlm})"
        return d

    # ---------------- inference ----------------
    def candidate_ids(self) -> list[list[int]]:
        if self._cand_ids is None:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
            self._cand_ids = [tok(s + TARGET_SUFFIX, add_special_tokens=False)["input_ids"] for s in SUBTASKS]
        return self._cand_ids

    @torch.no_grad()
    def predict_subtask(self, batch: dict[str, Tensor]) -> tuple[list[int], Tensor]:
        """Best subtask index per sample (prompt must not contain the subtask) and the [B, n] log-prob scores."""
        self.eval()
        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        scores = self.model.score_subtasks(images, img_masks, tokens, masks, self.candidate_ids())
        return scores.argmax(dim=1).tolist(), scores

    def _append_subtask(self, tokens, masks, idx: list[int]):
        tokens, masks = tokens.clone(), masks.clone()
        ar = torch.zeros_like(tokens)
        for b, i in enumerate(idx):
            ids = self.candidate_ids()[i]
            n = int(masks[b].sum())
            if n + len(ids) > tokens.shape[1]:
                raise ValueError("no room for the subtask in the prompt; raise tokenizer_max_length")
            tokens[b, n: n + len(ids)] = torch.tensor(ids, device=tokens.device)
            masks[b, n: n + len(ids)] = True
            ar[b, n: n + len(ids)] = 1
        return tokens, masks, ar

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], subtask: list[int] | None = None, **kwargs) -> Tensor:
        """Action chunk. The prompt must not contain the subtask: the model picks it (policy.last_subtask),
        unless `subtask` (one index per sample) is given, e.g. by the server when a per-subtask LoRA adapter
        acts and the plain model has already chosen the subtask."""
        self.eval()
        tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        loss_mask = batch.get(OBS_SUBTASK_LOSS_MASK)
        if subtask is not None:  # subtask chosen by the caller
            idx = [int(i) for i in subtask]
            self.last_subtask = idx
            tokens, masks, ar = self._append_subtask(tokens, masks, idx)
        elif loss_mask is None or not bool(loss_mask.any()):  # no subtask given: choose it
            idx, _ = self.predict_subtask(batch)
            self.last_subtask = idx
            tokens, masks, ar = self._append_subtask(tokens, masks, idx)
        else:  # subtask given (teacher forcing / offline eval)
            ar = batch[OBS_SUBTASK_AR_MASK]
        images, img_masks = self._preprocess_images(batch)
        self.model._pending_lang_ar = ar  # noqa: SLF001
        try:
            actions = self.model.sample_actions(images, img_masks, tokens, masks, **kwargs)
        finally:
            self.model._pending_lang_ar = None  # noqa: SLF001
        return actions[:, :, : self.config.output_features[ACTION].shape[0]]
