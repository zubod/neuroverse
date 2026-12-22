"""Probe Reptile input sensitivity and the effect of one outer update.

Uses immutable Run #39 checkpoints as starting points. For each seed, four
independent task-specific PPO learners adapt for 2,048 environment steps.
Their adapted parameters are then combined with the production Reptile outer
update (epsilon=0.1). No source checkpoint is overwritten.
"""
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from environment import EmbodiedSurvivalEnv
from train_reptile import clone_policy_state, apply_policy_state, reptile_outer_update
from train_transfer import META_TRAIN_TASKS, make_env

ARTIFACT = Path("artifacts/run39")
OUTPUT = Path("artifacts/reptile_state_sensitivity")
SEEDS = (101, 202, 303)
INNER_STEPS = 2048
META_STEP_SIZE = 0.1
THIRST_LEVELS = (15.0, 40.0, 70.0, 95.0)


def checkpoint_path(name):
    matches = list(ARTIFACT.rglob(name))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {name}; found {len(matches)}")
    return matches[0]


def selected_tasks():
    # Two water geometries, with distinct resource and need-rate settings.
    selected = []
    for center in ((8, 8), (23, 23)):
        matches = [task for task in META_TRAIN_TASKS if tuple(task["water_center"]) == center]
        selected.append(matches[0])
        selected.append(matches[-1])
    return selected


def make_probe_obs(task, position_name, thirst):
    env = EmbodiedSurvivalEnv(task_config=task)
    env.reset(seed=70001)
    cx, cy = task["water_center"]
    if position_name == "near_water":
        env.x, env.y = cx + 1, cy
    else:
        env.x, env.y = 1, 1
    env.thirst = float(thirst)
    env.hunger = 30.0
    env.energy = 80.0
    obs = env._observation().copy()
    water_distance = min(abs(wx-env.x) + abs(wy-env.y) for wx, wy in env._water_cells())
    env.close()
    return obs, water_distance


def inspect_policy(model, task):
    rows = []
    gradients = []
    entropies = []
    for position in ("near_water", "far_corner"):
        for thirst in THIRST_LEVELS:
            obs, distance = make_probe_obs(task, position, thirst)
            x = torch.tensor(obs, dtype=torch.float32, device=model.device).reshape(1, -1)
            x.requires_grad_(True)
            dist = model.policy.get_distribution(x).distribution
            probs = dist.probs
            p_drink = probs[0, 9]
            log_p_drink = torch.log(torch.clamp(p_drink, min=1e-12))
            grad = torch.autograd.grad(log_p_drink, x, retain_graph=False)[0][0]
            probs_np = probs.detach().cpu().numpy()[0]
            entropy = float(-(probs * torch.log(torch.clamp(probs, min=1e-12))).sum().detach().cpu())
            grad_np = grad.detach().cpu().numpy()
            rows.append({
                "position": position,
                "thirst": thirst,
                "water_distance": int(distance),
                "drink_probability": float(probs_np[9]),
                "argmax_action": int(np.argmax(probs_np)),
                "entropy_nats": entropy,
                "input_gradient_log_p_drink": grad_np.tolist(),
            })
            gradients.append(np.abs(grad_np))
            entropies.append(entropy)
    gradients = np.asarray(gradients)
    # Feature order is documented in environment._observation().
    feature_names = [
        "hunger", "thirst", "energy", "x", "y", "age",
        "plant_dx", "plant_dy", "plant_distance", "plant_biomass",
        "water_dx", "water_dy", "water_distance", "local_plant_density",
        "last_action_success", "plant_toxicity", "tolerance",
    ]
    first_layer = None
    for name, parameter in model.policy.named_parameters():
        if name.endswith("mlp_extractor.policy_net.0.weight") and parameter.ndim == 2:
            first_layer = {
                "parameter_name": name,
                "column_l2_norms": torch.linalg.vector_norm(parameter.detach(), dim=0).cpu().numpy().tolist(),
            }
            break
    return {
        "probes": rows,
        "mean_entropy_nats": float(np.mean(entropies)),
        "mean_abs_log_p_drink_input_gradient": {
            name: float(value) for name, value in zip(feature_names, gradients.mean(axis=0))
        },
        "policy_first_layer_input_column_norms": first_layer,
        "drink_probability_by_position": {
            position: [
                next(row["drink_probability"] for row in rows
                     if row["position"] == position and row["thirst"] == thirst)
                for thirst in THIRST_LEVELS
            ]
            for position in ("near_water", "far_corner")
        },
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tasks = selected_tasks()
    report = {
        "experiment": "Reptile input-feature sensitivity and one-step outer-update ablation",
        "source_run_id": 51147096283,
        "source_artifact_id": 17585797518,
        "source_checkpoints_immutable": True,
        "training": {
            "seeds": list(SEEDS),
            "inner_steps_per_task": INNER_STEPS,
            "meta_step_size": META_STEP_SIZE,
            "tasks": tasks,
            "optimizer_state": "fresh PPO optimizer per task; only policy parameters initialized from checkpoint",
        },
        "observation_feature_order": [
            "hunger", "thirst", "energy", "x", "y", "age",
            "plant_dx", "plant_dy", "plant_distance", "plant_biomass",
            "water_dx", "water_dy", "water_distance", "local_plant_density",
            "last_action_success", "plant_toxicity", "tolerance",
        ],
        "seeds": [],
    }

    for seed in SEEDS:
        checkpoint = checkpoint_path(f"reptile_ppo_seed_{seed}.zip")
        base = PPO.load(str(checkpoint), device="cpu")
        base_state = clone_policy_state(base)
        seed_record = {
            "seed": seed,
            "checkpoint": checkpoint.name,
            "initial_policy": inspect_policy(base, tasks[0]),
            "task_adaptations": [],
        }
        adapted_states = []
        for task_index, task in enumerate(tasks):
            env = make_env(task_config=task)
            model = PPO.load(str(checkpoint), env=env, device="cpu")
            model.policy.optimizer.state.clear()
            model.learn(total_timesteps=INNER_STEPS, reset_num_timesteps=False)
            adapted_state = clone_policy_state(model)
            adapted_states.append(adapted_state)
            seed_record["task_adaptations"].append({
                "task_index": task_index,
                "task_config": task,
                "policy": inspect_policy(model, task),
                "actual_additional_timesteps": int(model.num_timesteps) - int(base.num_timesteps),
            })
            env.close()
            del model

        outer_state = reptile_outer_update(base_state, adapted_states, META_STEP_SIZE)
        apply_policy_state(base, outer_state)
        seed_record["outer_updated_policy"] = inspect_policy(base, tasks[0])
        # Parameter displacement quantifies whether outer averaging preserves
        # or attenuates task-specific movement.
        squared_initial = 0.0
        squared_outer = 0.0
        for name, initial in base_state.items():
            squared_initial += float(torch.sum(initial.float() ** 2))
            delta = outer_state[name].float() - initial.float()
            squared_outer += float(torch.sum(delta ** 2))
        seed_record["outer_update"] = {
            "parameter_l2_delta": math.sqrt(squared_outer),
            "initial_parameter_l2": math.sqrt(squared_initial),
            "relative_parameter_delta": math.sqrt(squared_outer) / max(math.sqrt(squared_initial), 1e-12),
            "tasks_averaged": len(adapted_states),
        }
        report["seeds"].append(seed_record)
        del base

    output = OUTPUT / "reptile_state_sensitivity.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"STATE_SENSITIVITY_REPORT={output}")
    for seed in report["seeds"]:
        print("\nSEED", seed["seed"])
        for label in ("initial_policy", "outer_updated_policy"):
            row = seed[label]
            print(label, "near", [round(x, 4) for x in row["drink_probability_by_position"]["near_water"]],
                  "far", [round(x, 4) for x in row["drink_probability_by_position"]["far_corner"]],
                  "entropy", round(row["mean_entropy_nats"], 4))
        for task in seed["task_adaptations"]:
            row = task["policy"]
            print("adapted task", task["task_index"],
                  "near", [round(x, 4) for x in row["drink_probability_by_position"]["near_water"]],
                  "far", [round(x, 4) for x in row["drink_probability_by_position"]["far_corner"]])
        print("outer update", seed["outer_update"])


if __name__ == "__main__":
    main()
