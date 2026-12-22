"""Train and compare a from-scratch PPO policy against a transparent baseline."""
import argparse
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv
from environment import EmbodiedSurvivalEnv

def baseline_action(obs):
    hunger, thirst = (obs[0]+1)/2, (obs[1]+1)/2
    pdx, pdy, pdist = obs[6], obs[7], (obs[8]+1)/2
    wdx, wdy, wdist = obs[10], obs[11], (obs[12]+1)/2
    if thirst > .34 and wdist <= (1.0 / 64.0):
        return 9
    if hunger > .34 and pdist <= (1.0 / 64.0):
        return 8
    if thirst > hunger:
        dx, dy = int(np.sign(wdx)), int(np.sign(wdy))
    elif hunger > .34:
        dx, dy = int(np.sign(pdx)), int(np.sign(pdy))
    else:
        dx, dy = 0, 1
    return {(-1,-1):0,(0,-1):1,(1,-1):2,(-1,0):3,(1,0):4,
            (-1,1):5,(0,1):6,(1,1):7}.get((dx,dy), 6)

def evaluate_policy(policy, seeds, deterministic=True):
    rows = []
    for seed in seeds:
        env = EmbodiedSurvivalEnv()
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            action = policy(obs) if callable(policy) else policy.predict(
                obs, deterministic=deterministic)[0]
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        rows.append({k:info[k] for k in (
            "survival_steps","food_eaten","water_drunk","episode_return")})
    return {
        "episodes":len(rows),
        "mean_survival_steps":float(np.mean([r["survival_steps"] for r in rows])),
        "mean_food_eaten":float(np.mean([r["food_eaten"] for r in rows])),
        "mean_water_drunk":float(np.mean([r["water_drunk"] for r in rows])),
        "mean_episode_return":float(np.mean([r["episode_return"] for r in rows])),
        "details":rows,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--eval-episodes", type=int, default=30)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts/embodied_agent"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    check_env(EmbodiedSurvivalEnv(), warn=True)
    seeds = list(range(10_000, 10_000 + args.eval_episodes))
    baseline = evaluate_policy(baseline_action, seeds)
    vec_env = DummyVecEnv([lambda: EmbodiedSurvivalEnv()])
    model = PPO("MlpPolicy", vec_env,
        policy_kwargs={"net_arch":{"pi":[64,64],"vf":[64,64]}},
        learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10,
        gamma=.99, gae_lambda=.95, clip_range=.2, ent_coef=.015,
        verbose=1, seed=args.train_seed, device="auto")
    model.learn(total_timesteps=args.timesteps)
    model.save(args.output / "ppo_embodied_agent")
    learned = evaluate_policy(model, seeds)
    report = {
        "experiment":"NEURO CORE embodied-agent PPO pilot",
        "policy_initialization":"random",
        "language_model_required":False,
        "training_algorithm":"PPO",
        "timesteps":args.timesteps,
        "training_seed":args.train_seed,
        "evaluation_seeds":seeds,
        "baseline":baseline,
        "trained_policy":learned,
        "improvement":{
            "survival_steps":learned["mean_survival_steps"]-baseline["mean_survival_steps"],
            "episode_return":learned["mean_episode_return"]-baseline["mean_episode_return"],
        },
        "interpretation":"Experimental only. Require held-out seeds and repeated runs before claiming generalization."
    }
    (args.output/"evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
