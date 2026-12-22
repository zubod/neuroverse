"""Repeat the embodied PPO pilot with independent initializations and held-out episodes."""
import argparse
import json
from pathlib import Path
import statistics

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from environment import EmbodiedSurvivalEnv
from train_ppo import baseline_action, evaluate_policy


METRICS = ("survival_steps", "food_eaten", "water_drunk", "episode_return")


def summarize(group):
    details = group["details"]
    result = {"episodes": len(details)}
    for metric in METRICS:
        values = [float(row[metric]) for row in details]
        result[metric] = {
            "mean": statistics.fmean(values),
            "median": statistics.median(values),
            "population_sd": statistics.pstdev(values),
            "min": min(values),
            "max": max(values),
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[43, 44])
    parser.add_argument("--eval-seed-start", type=int, default=20_000)
    parser.add_argument("--output", type=Path, default=Path("artifacts/embodied_agent_replicates"))
    args = parser.parse_args()
    if args.timesteps <= 0 or args.eval_episodes <= 0 or not args.train_seeds:
        raise SystemExit("timesteps, eval episodes and at least one train seed must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    check_env(EmbodiedSurvivalEnv(), warn=True)

    eval_seeds = list(range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes))
    baseline = evaluate_policy(baseline_action, eval_seeds)
    results = []
    for train_seed in args.train_seeds:
        vec_env = DummyVecEnv([lambda: EmbodiedSurvivalEnv()])
        model = PPO(
            "MlpPolicy", vec_env,
            policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}},
            learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
            gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.015,
            verbose=1, seed=train_seed, device="auto",
        )
        model.learn(total_timesteps=args.timesteps)
        checkpoint = args.output / f"ppo_embodied_agent_seed_{train_seed}"
        model.save(checkpoint)
        vec_env.close()

        # Verify the serialized checkpoint is loadable before evaluating it.
        loaded = PPO.load(str(checkpoint), device="cpu")
        evaluation = evaluate_policy(loaded, eval_seeds)
        record = {
            "training_seed": train_seed,
            "requested_timesteps": args.timesteps,
            "actual_timesteps": int(loaded.num_timesteps),
            "evaluation_seeds": eval_seeds,
            "baseline": baseline,
            "trained_policy": evaluation,
            "summary": {
                "baseline": summarize(baseline),
                "trained_policy": summarize(evaluation),
            },
            "checkpoint_reload_verified": True,
        }
        report_path = args.output / f"evaluation_seed_{train_seed}.json"
        report_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append({
            "training_seed": train_seed,
            "actual_timesteps": int(loaded.num_timesteps),
            "summary": record["summary"],
            "checkpoint_reload_verified": True,
            "checkpoint": checkpoint.name + ".zip",
            "report": report_path.name,
        })
        del loaded, model

    manifest = {
        "experiment": "NEURO CORE PPO independent-seed replication",
        "training_seeds": args.train_seeds,
        "evaluation_seeds": eval_seeds,
        "timesteps_per_seed": args.timesteps,
        "baseline_summary": summarize(baseline),
        "replicates": results,
        "interpretation": (
            "Replication on held-out episode seeds within the same environment distribution. "
            "This is not a novel-task transfer or learning-to-learn test."
        ),
    }
    (args.output / "replication_summary.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
