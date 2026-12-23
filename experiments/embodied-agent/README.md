# NEURO CORE — Embodied Agent PPO Pilot

Status: isolated research prototype; **not connected to the live NEUROVERSE site**.

## Purpose

Test whether a compact policy network can learn survival behavior from experience in a changing world without a pretrained game model, imported gameplay knowledge, or a language model.

The policy starts with random weights. It receives a 17-value structured observation and selects one of ten actions: eight movement directions, eat, or drink. The environment returns measured changes in hunger, thirst, energy, survival and exploration. PPO updates the policy from collected trajectories.

The agent is not given a map, resource coordinates, a scripted curriculum, or a pretrained policy.

## Why this is the first step

The active ecosystem already has structured state variables, resources, movement and survival dynamics. This pilot isolates the learning mechanism before it is allowed to control the live character. It does not modify the live browser runtime, existing world saves, the browser model, or production.

This environment is a small training twin, not yet a byte-for-byte reproduction of the browser simulation. After learning is demonstrated, its observation/action adapter must be aligned with the actual browser world and tested against exact transition rules.

## Run in Colab or Python

```bash
pip install -r requirements.txt
python train_ppo.py --timesteps 300000 --eval-episodes 30
```

Artifacts are written to `artifacts/embodied_agent/`:
- `ppo_embodied_agent.zip` — trained policy checkpoint;
- `evaluation.json` — baseline and trained-policy comparison on identical fixed seeds.

## Evaluation gates

1. The environment passes Gymnasium's environment checker.
2. Training completes and the checkpoint reloads.
3. The trained policy is evaluated on held-out seeds not used for training.
4. It is compared with the transparent rule baseline on identical seeds.
5. The result is repeated with at least three independent training seeds before claiming robust improvement.
6. Only after these gates pass should an adapter be designed for the live ecosystem.

Primary metrics: survival steps, food interactions, water interactions, episode return, and variance across seeds. A single successful run is not proof of self-development.

## Constraints

- No changes to `main`, Production, the live site, or archived language-model work.
- No Qwen dependency in this first experiment; the learned policy must demonstrate that it can acquire basic behavior from experience alone.
- PPO is the optimization algorithm, not a pretrained AI model.
- The prototype does not establish consciousness, general intelligence, or open-ended evolution.


## Independent-seed replication

After the first successful pilot, repeat the experiment with fresh random initializations and a disjoint evaluation-seed range:

```bash
python train_replicates.py --timesteps 300000 --eval-episodes 100 --train-seeds 43 44 --eval-seed-start 20000
```

The replication script:
- trains two independent policies from random initialization;
- evaluates both and the same rule baseline on 100 episode seeds not used by the first pilot's evaluation;
- saves each checkpoint, reloads it with Stable-Baselines3, and evaluates the reloaded checkpoint;
- reports mean, median, population standard deviation, minimum and maximum for survival, food, water and episode return.

This checks repeatability and checkpoint usability under the same environment distribution. It does **not** test transfer to novel task parameters or learning-to-learn. Those require a separate domain-shift/adaptation benchmark.


## Transfer and fast-adaptation benchmark

The next experiment asks whether an initialization learned across a family of worlds adapts to a genuinely held-out task faster than a fresh policy trained from scratch.

Run manually through the dedicated GitHub Actions commit marker `[meta-learn]`:

```bash
python train_transfer.py --meta-timesteps 150000 --eval-episodes 5 --train-seeds 101 202 303
```

Protocol:
- Meta-training samples episodes from 32 configurations built from two water locations, two plant counts, two toxicity ceilings, two hunger rates and two thirst rates.
- Evaluation uses four held-out configurations with unseen water locations and unseen values/combinations for the resource and need parameters. Held-out configurations are never passed to meta-training.
- Three independent meta-training seeds (101, 202, 303) are required.
- On each held-out task, compare a frozen meta-policy, the meta-initialized policy fine-tuned on that task, and a random-initialized policy trained from scratch.
- Both adaptive policies receive the same online environment-interaction budgets: 0, 1,024, 5,120 and 10,240 steps. PPO rollout size is 256, so these budgets are exact.
- The pretrained policy's Adam optimizer state is cleared before fine-tuning; only learned policy/value initialization is transferred.
- Every checkpoint is reloaded through Stable-Baselines3. Reports include per-episode data, mean/median/dispersion, and paired meta-versus-scratch deltas across held-out tasks and training seeds.

Interpretation gate:
- Evidence for faster learning requires the meta-initialized policy to improve more quickly than scratch under the same interaction budget across multiple held-out tasks and independent seeds, not merely to have a higher zero-shot score.
- Report uncertainty and task-level failures; do not select only the best seed or task.
- This is still a controlled benchmark in a simplified training twin, not proof of consciousness, open-ended learning, or transfer to the live browser simulation.
- The benchmark does not authorize integration into the live NEUROVERSE world. That remains a separate later step after the learning-to-learn acceptance gate.


### Read-only Run 65 actor diagnostics

The workflow supports two independent, inference-only audits of the immutable Run 65 checkpoints:
- `[reptile-run65-layer-logit-audit]`: compares frozen/adapted actor policy layers, action-head rows, logits, and action probabilities on controlled near/far-water and thirst probes.
- `[reptile-run65-param-audit]`: measures actor/critic parameter movement and state-conditioned policy outputs across the same 12 seed/task groups.

Neither job performs training or optimizer updates, nor writes or promotes checkpoints. Both are intended to explain the already-observed frozen-to-adapted policy changes; neither is an acceptance test for learning-to-learn.


### Run 65 global-translation invariance audit (read-only)

The `diagnose_run65_translation_invariance.py` audit translates the agent, nearest plant, water geometry and water-center task together by four in-bounds offsets. It preserves need levels, relative directions and resource distances while changing only the absolute x/y observation channels. It compares all six frozen and 24 adapted immutable Run 65 checkpoints on the identical Run 142 probe bank. This is inference-only: no environment steps, optimizer updates, training, checkpoint writes or promotions. The report includes both the original P(DRINK) sensitivity and a full 10-action probability-vector decomposition (total variation, KL divergence, per-action probability shifts, and deterministic argmax agreement) for each translation and state subgroup.

Trigger the dedicated workflow with commit message tag `[reptile-run65-translation-audit]`. It downloads the immutable Run 65 checkpoint artifact and the Run 142 fixed-state probe artifact.

The audit resolves downloaded checkpoint and probe-bank files by exact filename, so artifact extraction paths may be nested without breaking the read-only run.


The translation audit also reports a boundary-safe subset: both the original and translated agent positions retain at least one free cell to every world edge, ensuring all eight movement actions remain unblocked by world clipping. This separates genuine dependence on absolute coordinates from legitimate edge-action availability.


## Isolated PPO v2 relational-observation candidate

The v2 candidate is a separate environment class in `environment_v2.py`; it inherits the original v1 transition and reward dynamics without modifying them. Its 25-value observation removes absolute x/y coordinates, selects the nearest edible plant when one exists, and explicitly reports whether eating/drinking is currently possible and which of the eight movement actions are legal. The v2 unit tests include translation invariance and v1 transition/reward parity.

Run the paired held-out comparison with `[ppo-v2-candidate]` (one environment) or `[ppo-v2-parallel]` (eight parallel environments). Both use the Run65 PPO hyperparameters and interaction budget, compare against the immutable Run65 v1 multi-task PPO checkpoint for the same seed, and evaluate deterministic and stochastic v2 behavior on identical held-out episode seeds. These are isolated research candidates; no checkpoint is promoted and no browser/Production environment is changed.


The boundary-safe translation-control rerun uses the same immutable Run65 checkpoints and Run142 probe bank; it is inference-only and reports full ten-action TV/KL/argmax metrics on the subset where world-edge clipping cannot change action availability.


The PPO mechanics replay is repeated after the float32 Manhattan-distance binning regression fix. The replay validates that decoded distance=1 remains in the adjacent bucket before attributing successful drink transitions to state cells; it is a diagnostic training replay, not a checkpoint promotion.


PPO v2 training now pins CPU math-library and PyTorch thread pools to one thread and enables deterministic PyTorch algorithms; the run manifest records these settings. This is intended to make same-seed CPU replications comparable across workflow runs.


The matched-seed deterministic PPO v2 baseline is intentionally repeated in a second workflow run to verify checkpoint-level reproducibility across independent GitHub runners.


A deterministic CPU rerun of the survival-bonus ablation is used to compare reward changes against the deterministic matched-seed v2 baseline without confounding from the previously observed same-seed training variance.


The fixed-state v2 preference audit probes thirst/hunger combinations and resource distances with geometry-valid observations, then compares DRINK/EAT probabilities and deterministic argmax actions in default and KL-ablation checkpoints. It is inference-only.


The fixed-state action-preference audit now compares default-reward, lower-entropy/target-KL, and survival-bonus PPO v2 checkpoints on the same valid observation bank.


The survival-bonus PPO v2 checkpoint receives the same read-only action-temperature sweep to test whether its improved stochastic survival can be improved further without retraining.


The next reward ablation uses a maximum-need potential: only reduction of the currently larger of hunger/thirst receives need-relief credit, while energy relief remains weighted. Combined with the survival bonus, this tests whether PPO will stop choosing water solely because it is available and instead prioritize the more urgent survival need.


Stochastic held-out PPO evaluation now resets the Torch sampling stream from each episode seed, pairing action-sampling randomness across policies evaluated on the same initial conditions.


Repeat the max-need reward ablation with per-episode paired stochastic sampling after the evaluation-seed fix, so the final comparison does not depend on unrelated global Torch RNG advancement.


Cross-run deterministic checkpoints differed despite identical source/runtime settings. A same-runner, same-process reproducibility check now repeats the same seed twice with all RNGs reset and compares policy tensors, distinguishing host-level numerical variation from an internal seeding defect.


Reward-signal diagnostic: compare the original clipped reward interval [-0.1, 0.1] with a wide [-10, 10] interval (effectively unclipped for this environment). The v2 test suite asserts reward-component accounting under wide bounds and explicitly tests the default positive-relief clipping cap. Run tags: `[ppo-v2-unclipped]` for the default survival/entropy settings; `[ppo-v2-unclipped-survival]` for stronger survival bonus plus lower entropy and target-KL early stopping.


The higher-survival reward ablation changes only the survival bonus to 0.01 and PPO entropy/KL settings (entropy 0.005, target KL 0.03), while keeping the same wide reward bounds, observations, world dynamics, tasks, seeds, and interaction budget.


PPO v2 can optionally warm-start its actor by behavior cloning an observation-only survival-rule teacher on the 32 meta-training tasks. The critic remains uninitialized and PPO then performs the full environment-interaction training budget. The teacher data never includes held-out tasks; both BC-only and PPO-fine-tuned checkpoints are evaluated on the same held-out episodes. This is a research bootstrap baseline, not a hard-coded runtime policy or a claim of autonomous self-learning.


A paired BC warm-start run with the sum-of-needs reward mode is kept separate from the max-need candidate, because the max-need PPO ablation did not improve held-out survival. Both use the same teacher-only training-task demonstrations, unclipped reward bounds, survival bonus, PPO budget, seeds, and evaluation episodes.


Invalid-action masking candidate: the v2 environment exposes a Boolean validity mask for the eight movement actions plus eat/drink. A separate SB3-Contrib MaskablePPO run uses this mask during rollout collection, policy updates and inference, and compares against the same standard v2 survival-reward checkpoint, Run65 v1 checkpoint and observation-only rule teacher. This isolates invalid-action masking from reward and observation changes.


The maskable variant also has a unit test that repeatedly samples from MaskablePPO with the environment's live validity mask and asserts that no masked action is selected. CI runs this alongside the v2 observation, reward-accounting, imitation and Gymnasium checker tests.


Reward-shaping v2 includes `potential_sum` and `potential_max` modes. These compute the gamma-matched shaping term `gamma * Phi(next_state) - Phi(state)` with a zero next potential only on true termination (not time-limit truncation). The PPO v2 experiment uses gamma0.99 and potential_discount0.99. This is evaluated as a separate BC+PPO candidate against the sum-delta BC+PPO run; existing sum/max modes and the default environment remain unchanged.


The default reward-config regression now explicitly includes the potential_discount metadata field (0.99); the original survival, exploration, invalid-action, clipping and terminal coefficients remain unchanged. The potential-shaped candidate is gated on the full environment/unit suite passing before any training job starts.


A read-only inference sweep is queued for the stronger unclipped PPO candidate (survival bonus0.01, entropy0.005, target-KL0.03). It will compare greedy argmax and categorical sampling temperatures0.5/0.75/1/1.25/1.5/2 on the same held-out episode seeds, without training or checkpoint modification.


A stricter MaskablePPO comparison is added against the exact strong unclipped standard PPO v2 checkpoints (survival bonus0.01, sum-need, entropy0.005, target-KL0.03, reward bounds[-10,10]). Both standard and masked policies share the same initialization seeds, PPO budget, task set, held-out episode seeds and reward configuration; the standard checkpoint SHA-256 values are verified before comparison. This isolates invalid-action masking from reward/hyperparameter changes.


A paired BC+PPO sum-need experiment now combines the successful teacher actor warm start with the strong unclipped reward configuration (survival bonus0.01, entropy0.005, target-KL0.03). This tests whether the strongest reward/KL settings improve on the current BC+PPO sum candidate while keeping the teacher dataset, architecture, seeds, PPO budget and held-out evaluation fixed.


The current best BC+PPO sum-need checkpoint set also receives a read-only inference-temperature sweep (greedy,0.5,0.75,1,1.25,1.5,2). The diagnostic reads the exact reward configuration from the source training artifact so episode-return reporting uses the same reward definition; it does not modify weights or run optimizer steps.


A same-process reproducibility audit now runs the full BC+PPO sum-need pipeline twice sequentially with identical seeds on one runner. It compares teacher dataset hashes, BC actor state hashes, final PPO state hashes and held-out task survival. This separates exact same-runner determinism from the cross-runner sensitivity observed in independent GitHub Actions jobs.


An independent no-BC replication of the strongest unclipped PPO v2 candidate is queued with identical seeds, initialization offset, task distribution, PPO hyperparameters and held-out episode seeds. It records per-policy tensor hashes and runner hardware metadata to measure cross-run variation separately from same-process determinism.


The inference-temperature diagnostic now supports both standard PPO and SB3-Contrib MaskablePPO. A read-only sweep is queued for the matched strong MaskablePPO checkpoints at temperatures0/0.5/0.75/1/1.25/1.5/2, using the exact same held-out episode seed block as its training report and applying the environment's action mask at every decision.
