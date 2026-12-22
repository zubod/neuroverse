# Run 39 inference-mode ablation

This diagnostic reuses immutable checkpoints from GitHub Actions Run 39 (artifact 17585797518).
It compares deterministic argmax inference with stochastic categorical sampling on the same
six task configurations, three model seeds, and five episode seeds per task.

It also probes policy action probabilities at four thirst levels (15, 40, 70, 95) while
holding the rest of the observation context stable, both adjacent to water and at a far corner.

No model is trained or modified. No environment transition or reward is changed. Results
are diagnostic only and cannot authorize checkpoint integration.
