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
