# Boundary feedback paired replay

This controlled diagnostic replays the immutable Run #39 Reptile and multi-task PPO checkpoints in two environment implementations:

- pre-fix environment from commit 19f1a23fcce4bdd94aef41504dd8f118677a76ee0ecefd43e1f58a063a4ee930;
- corrected environment from the boundary no-op fix, with source hash pinned in the diagnostic.

Design:
- 3 original training seeds, 6 task geometries, 5 paired episode seeds;
- deterministic and stochastic inference;
- identical episode seeds and reset PyTorch RNG for each stochastic pair;
- record boundary no-op counts, false-success reports, invalid-action reward, return, survival, water and food metrics;
- no optimizer updates, no retraining, and no checkpoint writes.

The diagnostic is a paired frozen-policy replay. It measures how the corrected feedback signal changes trajectories for policies trained on the old environment; it does not by itself establish the effect of retraining on the corrected environment or prove meta-learning.
