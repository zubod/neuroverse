# NEURO CORE — Transfer and Fast-Adaptation Protocol

## Research question

Does a policy initialization learned across a family of environment configurations acquire useful behavior on a held-out configuration faster than a randomly initialized policy given the same online interaction budget?

This is narrower than general intelligence and is the operational test required before claiming that the character has learned to learn.

## Task distributions

### Meta-training distribution

Episodes randomly sample one of 32 task configurations:

- water center: (8, 8) or (23, 23);
- plant count: 45 or 90;
- maximum plant toxicity: 0.30 or 0.80;
- hunger increase per step: 0.35 or 0.55;
- thirst increase per step: 0.40 or 0.65.

All Cartesian combinations are included. Each meta-training run uses a distinct initialization seed: 101, 202, or 303.

### Held-out task distribution

The following four configurations are excluded from meta-training:

1. water center (8, 23), 65 plants, toxicity ceiling 0.55, hunger rate 0.45, thirst rate 0.53;
2. water center (23, 8), 65 plants, toxicity ceiling 0.55, hunger rate 0.45, thirst rate 0.53;
3. water center (8, 23), 110 plants, toxicity ceiling 0.90, hunger rate 0.58, thirst rate 0.70;
4. water center (23, 8), 110 plants, toxicity ceiling 0.90, hunger rate 0.58, thirst rate 0.70.

These test configurations use unseen water locations and unseen parameter values, not just new random episode seeds.

## Compared methods

1. **Frozen meta-policy:** no adaptation; measures zero-shot transfer.
2. **Meta-initialized adaptation:** initialize PPO from the meta-trained weights and fine-tune on the held-out task.
3. **Scratch adaptation:** initialize PPO randomly and train on the same held-out task.

Meta-initialized and scratch policies use identical PPO hyperparameters and interaction budgets. The meta policy's Adam optimizer state is cleared before adaptation so the comparison isolates learned policy/value initialization rather than retained optimizer moments.

## Measurement

- Independent meta-training seeds: 101, 202, 303.
- Held-out tasks: 4.
- Evaluation episodes per task/checkpoint: 20 in the next replication (the earlier Run #28 used 5).
- Online adaptation budgets: 0, 1,024, 5,120, 10,240 environment steps.
- Metrics: survival, food interactions, water interactions, episode return.
- Reports preserve episode-level results, means, medians, population standard deviations, min/max, and paired meta-minus-scratch and meta-minus-frozen differences for each budget.
- Diagnostic telemetry includes per-action counts, failed eating/drinking attempts, blocked movement, mean and final distance to water, termination reason, and cumulative reward components. These diagnostics do not alter the transition or reward function.

## Decision rule

Do not claim learning-to-learn from zero-shot performance alone. Evidence requires the meta-initialized policy to improve faster than scratch under equal online data budgets across several held-out tasks and all independent seeds, with dispersion and failures visible. A positive aggregate must not hide a consistent failure on particular held-out tasks. Improvement must also be assessed against the frozen meta-policy, not only against scratch, because zero-shot transfer can otherwise be mistaken for fast adaptation.

A successful result would support faster adaptation within this specific environment family. It would not prove consciousness, unrestricted transfer, open-ended self-development, or readiness for integration into the live NEUROVERSE simulation.

## Reproducibility

The GitHub Actions workflow is isolated to `feature/core-evolution`, triggered by a commit containing `[meta-learn]`. It runs environment tests first, then three meta-training runs, and uploads checkpoints and complete reports as a 30-day Actions artifact. No change is made to `main`, Production, or the live website.


## Protocol v2 execution record

- Diagnostic replication uses the protocol above with 20 evaluation episodes per task/checkpoint, three independent training seeds (101, 202, 303), four held-out tasks, and adaptation budgets 0 / 1,024 / 5,120 / 10,240.
- This run is the final diagnostic replication of the existing multi-task PPO transfer baseline. It is not a Reptile experiment and must not be interpreted as evidence that the agent has learned to learn.
- The workflow is intentionally triggered separately from future Reptile runs so baseline and meta-learning results remain distinguishable.


## Protocol v3 — action-masked relational-observation transfer (2026-12-24)

- The v2 benchmark uses `EmbodiedSurvivalEnvV2` (25 relational/affordance observations) and SB3-Contrib MaskablePPO, with live action masks applied during meta-training, held-out adaptation, and evaluation.
- Task split remains 32 meta-training configurations and four held-out configurations defined above; no held-out task or episode is used for training or teacher data.
- Strong no-BC configuration: survival bonus0.01, sum-need reward, reward bounds[-10,10], entropy0.005, target-KL0.03; actor/critic networks [64,64].
- Three independent meta-training seeds101/202/303; 131,072 interactions/seed using four parallel environments. The same four-environment count is retained for adaptation so budgets0/1,024/5,120/10,240 are exact rollout multiples.
- Compared methods: frozen meta initialization, meta-initialized MaskablePPO adaptation, and fresh scratch MaskablePPO adaptation. Both adaptive methods receive identical held-out task, environment seeds, evaluation seeds, and interaction budgets. Adam optimizer state is cleared for meta initialization before adaptation; paired global RNG seeds are reset before each equal-budget update block. Checkpoint timestep and policy tensor hashes are verified after reload.
- Twenty evaluation episodes per task/checkpoint. Primary metrics: survival and episode return; secondary: water interactions and final water distance. Episode-level results and per-seed/task paired deltas are retained.
- This is a stronger action-masked multi-task transfer benchmark, not a Reptile outer-loop experiment. A positive result is transfer/fast-adaptation evidence only; it does not pass the full learning-to-learn acceptance gate without robust gains over both frozen and scratch policies across seeds and held-out tasks, and it does not authorize browser integration.
- First workflow attempt used eight meta-training environments and one adaptation environment. It completed successfully and is retained as exploratory evidence, but its report did not explicitly record each adapted checkpoint's actual timestep count/reload verification. It showed zero-shot transfer but adaptation reduced survival versus the frozen initialization, so it does not pass the gate. The corrected run fixes both meta-training and adaptation to four environments and records exact timesteps plus checkpoint reload hashes.


## Protocol v4 — Reptile outer loop with action-masked MaskablePPO v2 (2026-12-24)

- This is the actual first-order meta-learning experiment, distinct from Protocol v3 multi-task transfer. Each task learner starts from the same current meta parameters, performs task-specific MaskablePPO inner updates, and contributes to the Reptile outer update:
  `theta <- theta + epsilon * mean(phi_task - theta)`.
- Environment: `EmbodiedSurvivalEnvV2`, 25 relational/affordance observations, live action masks in every inner update, held-out adaptation and evaluation.
- Three seeds101/202/303. Sixteen outer iterations, four sampled meta tasks/iteration, 2,048 inner interactions/task, Reptile step size0.1. Four parallel environments are used throughout; total Reptile pretraining budget131,072 environment interactions/seed.
- A matched multi-task MaskablePPO baseline receives the same 131,072 interaction budget on the 32 meta-training tasks. Held-out adaptation compares frozen Reptile, adapted Reptile, frozen/adapted multi-task PPO, and scratch MaskablePPO using identical task/environment/evaluation seeds and equal online budgets0/1,024/5,120/10,240. Adam moments are not transferred into adaptation.
- Twenty evaluation episodes per held-out task/checkpoint. Full episode telemetry, per-task outer-loop history, action-mask legality, paired deltas, policy hashes and checkpoint reload verification are retained.
- This is the primary operational learning-to-learn gate for the current environment family. A pass requires reproducible improvement from Reptile adaptation over its own frozen initialization, the equally trained multi-task initialization (frozen and adapted), and scratch adaptation, across independent seeds and held-out tasks. Zero-shot transfer alone is insufficient. A pass would support faster adaptation only within this environment family, not consciousness or general intelligence.


### Reptile v2 quantitative acceptance rule (pre-registered)

At least one adaptation budget of 5,120 or 10,240 steps must satisfy all of the following:

1. Reptile-adapted mean survival is at least5% higher than each of: frozen Reptile, frozen multi-task MaskablePPO, adapted multi-task MaskablePPO, and scratch MaskablePPO.
2. Paired survival deltas are positive in at least9 of the12 seed-task groups, and the aggregate paired delta is positive separately for each of the three training seeds.
3. A 95% bootstrap confidence interval over the12 paired seed-task group means excludes zero. Do not treat the240 episodes as independent task samples; resample the12 paired groups to preserve task/seed clustering.
4. No held-out task has a negative mean Reptile-minus-frozen-Reptile survival delta across all three seeds, and episode return does not regress by more than5% against frozen Reptile.
5. The same candidate checkpoint and protocol must reproduce the direction of improvement on a fresh independent training-seed replication before any integration decision.

If any condition fails, record the result as transfer/adaptation evidence only and keep the learning-to-learn gate closed. This operational criterion is deliberately stricter than a positive overall mean.
