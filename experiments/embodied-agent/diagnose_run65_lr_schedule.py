"""Read-only audit of SB3 learning-rate schedules in Run 65 adaptation.

Loads immutable Run 65 checkpoints and simulates SB3's rollout-boundary schedule
updates without calling learn(). No optimizer step, environment interaction,
training, or checkpoint write is performed.
"""
import inspect
import json
import statistics
from pathlib import Path

import stable_baselines3
from stable_baselines3 import PPO
from stable_baselines3.common.base_class import BaseAlgorithm

ARTIFACT = Path("artifacts/run65")
OUTPUT = Path("artifacts/run65_lr_schedule_audit")
SEEDS = (101, 202, 303)
BUDGET_INCREMENTS = (1024, 4096, 5120)
METHODS = {
    "reptile": "reptile_ppo_seed_{seed}.zip",
    "multitask_ppo": "multitask_ppo_baseline_seed_{seed}.zip",
}


def checkpoint_path(filename):
    matches = sorted(ARTIFACT.rglob(filename))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one {filename!r}; found {len(matches)}")
    return matches[0]


def simulate_schedule(model, reset_first_call):
    """Mirror SB3 _setup_learn and rollout-boundary schedule updates."""
    original_num_timesteps = int(model.num_timesteps)
    num_timesteps = original_num_timesteps
    calls = []
    all_rates = []
    for call_index, increment in enumerate(BUDGET_INCREMENTS):
        reset = bool(reset_first_call and call_index == 0)
        if reset:
            num_timesteps = 0
        total_timesteps = increment if reset else increment + num_timesteps
        if increment % int(model.n_steps):
            raise AssertionError("Adaptation increment must be divisible by PPO n_steps")
        rates = []
        progress_values = []
        for _ in range(increment // int(model.n_steps)):
            num_timesteps += int(model.n_steps)
            model._update_current_progress_remaining(num_timesteps, total_timesteps)
            progress = float(model._current_progress_remaining)
            # PPO.train calls _update_learning_rate(optimizer), which assigns
            # this exact schedule value to optimizer.param_groups[*]["lr"].
            rate = float(model.lr_schedule(progress))
            rates.append(rate)
            all_rates.append(rate)
            progress_values.append(progress)
        calls.append({
            "increment_environment_steps": increment,
            "reset_num_timesteps": reset,
            "num_timesteps_at_call_end": num_timesteps,
            "total_timesteps_target": total_timesteps,
            "progress_remaining_first_update": progress_values[0],
            "progress_remaining_last_update": progress_values[-1],
            "learning_rate_first_update": rates[0],
            "learning_rate_last_update": rates[-1],
            "learning_rate_mean": statistics.fmean(rates),
            "learning_rate_max": max(rates),
            "rollout_updates": len(rates),
        })
    return {
        "saved_num_timesteps": original_num_timesteps,
        "final_simulated_num_timesteps": num_timesteps,
        "calls": calls,
        "overall_mean_learning_rate": statistics.fmean(all_rates),
        "rollout_update_count": len(all_rates),
    }


def main():
    setup_source = inspect.getsource(BaseAlgorithm._setup_learn)
    progress_source = inspect.getsource(BaseAlgorithm._update_current_progress_remaining)
    ppo_train_source = inspect.getsource(PPO.train)
    if "total_timesteps += self.num_timesteps" not in setup_source:
        raise RuntimeError("SB3 _setup_learn no longer matches the audited continuation semantics")
    if "1.0 - float(num_timesteps) / float(total_timesteps)" not in progress_source:
        raise RuntimeError("SB3 progress calculation differs from the audited formula")
    if "_update_learning_rate" not in ppo_train_source:
        raise RuntimeError("PPO.train no longer updates optimizer LR from the schedule")

    report = {
        "experiment": "Run 65 read-only PPO adaptation learning-rate schedule audit",
        "source_checkpoint_artifact_id": 17614452869,
        "training_performed": False,
        "optimizer_steps_performed": False,
        "environment_steps_performed": False,
        "checkpoint_files_modified": False,
        "stable_baselines3_version": stable_baselines3.__version__,
        "adaptation_budget_increments": list(BUDGET_INCREMENTS),
        "ppo_n_steps_expected": 256,
        "sb3_semantics_verified": {
            "continuation_adds_current_num_timesteps_to_total_target": True,
            "progress_remaining_is_one_minus_current_over_target": True,
            "ppo_train_updates_optimizer_learning_rate": True,
        },
        "checkpoints": {},
    }

    for seed in SEEDS:
        for method, pattern in METHODS.items():
            filename = pattern.format(seed=seed)
            model = PPO.load(str(checkpoint_path(filename)), device="cpu")
            if int(model.n_steps) != 256:
                raise RuntimeError(f"Unexpected n_steps={model.n_steps} in {filename}")
            initial_lr = float(model.policy.optimizer.param_groups[0]["lr"])
            legacy = simulate_schedule(model, reset_first_call=False)
            corrected_model = PPO.load(str(checkpoint_path(filename)), device="cpu")
            corrected = simulate_schedule(corrected_model, reset_first_call=True)
            report["checkpoints"][f"{method}_seed_{seed}"] = {
                "filename": filename,
                "saved_num_timesteps": int(model.num_timesteps),
                "saved_optimizer_lr_before_simulation": initial_lr,
                "initial_learning_rate_schedule_at_progress_1": float(model.lr_schedule(1.0)),
                "legacy_continuation_reset_false": legacy,
                "corrected_reset_on_first_adaptation_call": corrected,
                "mean_lr_ratio_corrected_over_legacy": (
                    corrected["overall_mean_learning_rate"]
                    / max(legacy["overall_mean_learning_rate"], 1e-30)
                ),
                "ppo_settings": {
                    "n_steps": int(model.n_steps),
                    "batch_size": int(model.batch_size),
                    "n_epochs": int(model.n_epochs),
                    "gamma": float(model.gamma),
                    "gae_lambda": float(model.gae_lambda),
                    "ent_coef": float(model.ent_coef),
                    "normalize_advantage": bool(model.normalize_advantage),
                },
            }
            del model, corrected_model

    ratios = [item["mean_lr_ratio_corrected_over_legacy"]
              for item in report["checkpoints"].values()]
    report["summary"] = {
        "checkpoint_count": len(ratios),
        "mean_corrected_to_legacy_lr_ratio": statistics.fmean(ratios),
        "min_corrected_to_legacy_lr_ratio": min(ratios),
        "max_corrected_to_legacy_lr_ratio": max(ratios),
        "interpretation": (
            "A materially elevated corrected/legacy ratio means Run 65 online "
            "adaptation used a learning-rate schedule suppressed by carrying "
            "pretraining timesteps into reset_num_timesteps=False. This confounds "
            "the Reptile-vs-PPO adaptation comparison; it does not by itself "
            "explain the direction of the learned policy."
        ),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "run65_lr_schedule_audit.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summary": report["summary"], "checkpoints": report["checkpoints"],
                      "output": str(target)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
