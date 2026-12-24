# NEURO CORE — Novel-task few-shot adaptation extension

## Purpose

This is an extension of TRANSFER_ADAPTATION_PROTOCOL.md Protocol v4. It does not replace or rewrite the pre-registered v4 acceptance rule. It asks whether the existing Reptile and multitask initializations can adapt to parameter configurations outside the original 32-task meta-training grid and four original held-out tasks.

A positive result is evidence of faster adaptation only within this simulation family. It is not evidence of open-ended learning, novelty discovery, causal understanding, consciousness, or general intelligence.

## Novel task configurations

The four tasks are identical to the zero-shot generalization benchmark:

| Task | Water center | Plants | Toxicity max | Hunger rate | Thirst rate | Shift |
|---|---:|---:|---:|---:|---:|---|
| 0 | (16, 8) | 65 | 0.55 | 0.45 | 0.53 | Unseen mid-edge water location |
| 1 | (16, 23) | 65 | 0.55 | 0.45 | 0.53 | Unseen mid-edge water location |
| 2 | (12, 18) | 35 | 0.95 | 0.62 | 0.74 | Interior water location; lower food count; higher toxicity and need rates |
| 3 | (20, 13) | 125 | 0.20 | 0.30 | 0.36 | Interior water location; higher food count; lower toxicity and need rates |

Tasks 0–1 isolate spatial configuration changes. Tasks 2–3 include parameter extrapolations outside the original training ranges. The underlying transition rules and object types remain unchanged.

## Compared methods

For each of the three source training seeds (101, 202, 303) and each novel task:

1. Frozen Reptile meta initialization.
2. Reptile meta-initialized MaskablePPO adaptation.
3. Frozen multitask MaskablePPO initialization.
4. Multitask-initialized MaskablePPO adaptation.
5. Scratch MaskablePPO adaptation.
6. Frozen DAgger round-3 initialization as an additional strong behavioral prior.

Reptile, multitask, and scratch adaptation use the existing Protocol v4 implementation and identical PPO settings, environment seeds, evaluation seeds, and interaction budgets. Adam optimizer state is cleared for Reptile and multitask before adaptation. The existing v4 comparison method and its deterministic evaluation mode are retained.

## Training and evaluation protocol

- Source seeds: 101, 202, 303; matching DAgger initialization seeds: 404, 505, 606.
- Adaptation environments: exactly four.
- PPO: learning rate 3e-4; n_steps256; batch_size64; n_epochs5; gamma0.99; gae_lambda0.95; clip_range0.2; entropy and target-KL from the existing v4 constants; policy/value networks [64,64].
- Budgets: 0, 1,024, 5,120, 10,240 environment interactions.
- Evaluation: 20 episodes per task/checkpoint, deterministic=True to match Protocol v4.
- Evaluation seeds are paired across methods within each training-seed/task group.
- Primary metrics: survival and episode return. Secondary: water interactions and final water distance. Preserve full episode-level telemetry.
- Four tasks × three training seeds produce 12 paired seed-task groups. Bootstrap confidence intervals resample these 12 groups, not individual episodes.

## Acceptance gate

Apply the same Reptile v2 quantitative rule from Protocol v4 at budgets5,120 and10,240:

1. Reptile-adapted mean survival at least5% above frozen Reptile, frozen multitask, adapted multitask, and scratch. Also report comparison against frozen DAgger; do not hide a regression against this strong external prior.
2. Positive paired Reptile-minus-comparator survival delta in at least9/12 seed-task groups; aggregate paired delta must be positive separately for each source training seed.
3. 95% bootstrap confidence interval over the12 paired seed-task group means excludes zero.
4. No task has a negative mean Reptile-minus-frozen-Reptile survival delta across all three seeds; episode return must not regress by more than5% against frozen Reptile.
5. A fresh independent evaluation/training-seed replication is required before any integration decision.

If any formal condition fails, record the result as transfer/adaptation evidence only and keep the learning-to-learn gate closed. This extension does not authorize promotion of any checkpoint or browser/Production integration.

## Safeguards and reporting

- Use immutable Run #357 Reptile/multitask checkpoints and the matching DAgger round-3 source artifact.
- Save only new adapted copies as workflow artifacts; never overwrite source checkpoints.
- Record source artifact IDs, checkpoint hashes, actual environment timesteps, optimizer-reset verification, policy hashes, CPU/runtime metadata, evaluation seeds, episode rows, paired group deltas, bootstrap intervals, and all failures.
- Work only in feature/core-evolution. Do not modify main, Production, browser simulation, or live NEUROVERSE.
- A workflow SUCCESS is not a scientific pass. The acceptance gate is evaluated separately from infrastructure status.
