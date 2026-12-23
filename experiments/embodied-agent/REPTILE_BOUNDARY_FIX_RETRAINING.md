# Reptile retraining after boundary feedback correction

Authorized by the user on 2026-12-23.

## Frozen protocol
- Implementation: train_reptile.py, byte-identical to Run #39 source (Git blob SHA-256 462fa6adc356a4560c628b7ce706abbab0190e3d95dfea06b8dd68836119afd4).
- Environment: corrected environment.py from boundary no-op fix commit 87a7c5de273be0184a8296322f9be390426989d9a1337a45913da315ded49bc7.
- Reptile outer iterations: 16.
- Task learners per outer iteration: 4.
- PPO inner steps per task: 2,048.
- Reptile meta step size: 0.1.
- Training seeds: 101, 202, 303.
- Planned Reptile pretraining interactions: 131,072 per seed.
- Multi-task PPO control is retrained in the same corrected environment with equal pretraining interactions.
- Held-out tasks: all four HELD_OUT_TASKS.
- Evaluation: 20 fixed episode seeds per held-out task, same existing evaluation protocol.
- Online adaptation budgets: 0, 1,024, 5,120, 10,240 environment steps.

## Integrity constraints
- This is an experimental twin, not the browser simulation or production site.
- Existing Run #39 checkpoint artifact remains immutable.
- New checkpoints and reports go to the workflow artifact for this commit.
- No changes to main, Production, or the website.
- Do not claim learning-to-learn success unless the existing multi-seed held-out acceptance comparisons pass.
