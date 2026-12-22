# Initial PPO training trigger

This marker commit intentionally requests the first CPU PPO run through GitHub Actions.
The workflow first runs the environment tests and Gymnasium checker; PPO training runs only if those checks pass.

Requested run:
- 300,000 training timesteps
- 30 fixed evaluation episodes
- training seed 42
- random policy initialization


## PPO pilot trigger — 2026-12-22

Requested initial CPU PPO training: 300,000 timesteps, 30 fixed evaluation episodes, training seed 42. This marker only requests execution; completion and artifacts must be verified from the corresponding GitHub Actions run.
