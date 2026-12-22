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
