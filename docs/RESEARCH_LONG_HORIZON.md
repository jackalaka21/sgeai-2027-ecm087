# Reading list: training multi-stage, long-horizon manipulation policies

Why this matters for us: the chamber task has 7 stages plus 5 wipe faces (13 points), lasts 2–5 min
(about 4–9k frames), and the eval gives the policy only cameras and joint states: no object poses and
no score. The papers below are grouped by the question they answer. Read them in the order given in
the "If you only read five" section.

## If you only read five

1. **π0.5** (Physical Intelligence, 2025): [arXiv 2504.16054](https://arxiv.org/abs/2504.16054).
   Our base model. Read the part on *high-level inference*: the same network first writes the next
   subtask as text, then generates actions conditioned on it. That is exactly our run 2.
2. **Hi Robot** (Shi et al., ICML 2025): [arXiv 2502.19417](https://arxiv.org/abs/2502.19417).
   It splits the work into a high-level VLM that writes subtasks and a low-level π0 that executes them.
   They also show how to *synthetically label* subtasks on existing demos, as we did with oracle states.
3. **VLA-OS** (Gao et al., NeurIPS 2025): [arXiv 2506.17561](https://arxiv.org/abs/2506.17561).
   A controlled comparison of action-only, integrated-planning and hierarchical VLAs.
   Hierarchical works best (at extra compute), and visually grounded plans beat pure-language plans.
   This is the closest thing to a "which design should we pick" answer.
4. **MemER** (Sridhar, Pan, Sharma, Finn, ICLR 2026): [arXiv 2510.20328](https://arxiv.org/abs/2510.20328).
   A high-level VLM keeps *keyframes as memory* and writes subtasks for a **π0.5** low-level policy.
   It addresses the problem that progress is often not visible in the current frame
   (our wipe faces: a wiped wall looks the same as an unwiped one).
5. **SARM** (Chen et al., ICLR 2026): [arXiv 2509.25358](https://arxiv.org/abs/2509.25358).
   A stage-aware reward model: it predicts the *stage* and the *progress within the stage* from video,
   trained from subtask annotations. **LeRobot ships it**, and pi05 already supports RA-BC
   (reward-aligned sample weighting). This is a cheap upgrade once run 2 works.

## By question

### How should a VLA decompose a long task?
- **π0.5**: high-level subtask text, then low-level actions, in one model. [2504.16054](https://arxiv.org/abs/2504.16054)
- **Hi Robot**: the same split, with two models. [2502.19417](https://arxiv.org/abs/2502.19417)
- **RT-H** (Belkhale et al., RSS 2024): an even finer middle layer of "language motions"
  ("move arm forward"), extracted automatically from proprioception. [2403.01823](https://arxiv.org/abs/2403.01823)
- **Embodied Chain-of-Thought, ECoT** (Zawalski et al., CoRL 2024): reason about the plan, the subtask,
  the motion and object boxes before acting. [2407.08693](https://arxiv.org/abs/2407.08693).
  Its follow-ups (ECoT-Lite [2505.08243](https://arxiv.org/abs/2505.08243),
  Fast ECoT [2506.07639](https://arxiv.org/abs/2506.07639)) deal with how slow full reasoning is.
- **VLA-OS**: a controlled comparison of these paradigms. [2506.17561](https://arxiv.org/abs/2506.17561)

### How does the policy know which stage it is in? (memory / non-Markovian tasks)
- **MemER**: keyframe memory plus a π0.5 executor. [2510.20328](https://arxiv.org/abs/2510.20328)
- **Explicit Language Memory for long-horizon VLAs** (Xu et al., 2026): the high-level model rewrites a
  short *text memory* and the next subtask every step. Their motivation is exactly our failure mode:
  without history, the policy skips stages or repeats completed ones.
  [2608.04765](https://arxiv.org/abs/2608.04765) (one listing says v3 was withdrawn; check before citing).
- Newer memory VLAs worth skimming: HiMe [2607.03449](https://arxiv.org/abs/2607.03449),
  SimpleMemVLA [2609.05533](https://arxiv.org/abs/2609.05533), ActMem [2611.25461](https://arxiv.org/abs/2611.25461).

### How do you train the VLM part without wrecking it?
- **Knowledge Insulation, π0.5+KI** (Driess et al., NeurIPS 2025): train the VLM backbone on discrete
  targets (text and FAST action tokens) and **stop gradients from the action expert into the VLM**.
  Training is faster, the language ability is kept, and generalisation is better.
  [2505.23705](https://arxiv.org/abs/2505.23705). Relevant because run 2 adds a text loss to the VLM.

### How do you use stage labels beyond prompting?
- **SARM** (stage and progress reward) and **RA-BC** (reweighting demos by progress):
  [2509.25358](https://arxiv.org/abs/2509.25358). SARM2 is a multi-task follow-up: [2606.10305](https://arxiv.org/abs/2606.10305).

## What we took from this for run 2

| Paper lesson | Our design |
|---|---|
| π0.5 / Hi Robot: predict the subtask as text, then act on it | One π0.5, prompt `Task … Done … Subtask: <predicted> Action:`, with a text loss on the subtask tokens |
| Memory papers: the current frame does not show progress | The prompt includes a **"Done:" list** of completed subtasks, kept by our policy server at eval time (no oracle needed) |
| Knowledge Insulation: protect the VLM when adding losses | Small weight on the text loss, VLM LoRA with low rank. Optionally stop action-expert gradients into the VLM |
| VLA-OS: hierarchical beats integrated but costs more | Start integrated (one model, no extra GPU). Fall back to a separate stage classifier if subtask accuracy is poor |
| SARM: stage/progress labels as a reward | Later: RA-BC weighting with our oracle-derived progress |
