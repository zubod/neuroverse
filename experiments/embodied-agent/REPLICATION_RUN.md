# Independent PPO replication run

This marker intentionally triggers the `[train-ppo-repeat]` GitHub Actions job.

Configuration: 300,000 PPO timesteps for each of training seeds 43 and 44; 100 held-out episode seeds beginning at 20000; checkpoint reload verification; comparison against the same rule-based baseline.

This is a repeatability check within the existing environment distribution, not a transfer or meta-learning result.
