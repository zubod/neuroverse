"""Held-out evaluation for the online one-step transition model."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
import random
from statistics import mean

from v3_stage_a_contract import SimulatorEntity
from v3_stage_b_filter_world import V3StageBFilterWorld
from v3_stage_c_transition_model import OnlineTransitionModel


@dataclass(frozen=True)
class TransitionScenario:
    scenario_id: str
    raw_effect: float
    processed_effect: float
    processing_cost: float
    expected_novelty: bool
    appearance: str = "amber"
    surface_hint: str = "rough"
    family_id: str = "family-a"

    def __post_init__(self):
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ValueError("scenario_id must be non-empty")
        for field in ("raw_effect", "processed_effect", "processing_cost"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{field} must be finite")
        for field in ("appearance", "surface_hint", "family_id"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a non-empty string")


TRAINING_SCENARIOS = (
    TransitionScenario("train-H1", -0.10, 0.20, 0.05, False),
    TransitionScenario("train-H2", -0.10, -0.20, 0.05, False),
)

EVALUATION_SCENARIOS = (
    TransitionScenario("known-H1", -0.10, 0.20, 0.05, False),
    TransitionScenario("known-H2", -0.10, -0.20, 0.05, False),
    TransitionScenario("shifted-H3", 0.10, 0.20, 0.05, True),
    TransitionScenario("shifted-H4", 0.10, -0.20, 0.05, True),
    TransitionScenario("heldout-raw", -0.05, 0.12, 0.07, False),
    TransitionScenario("heldout-processed", -0.10, 0.12, 0.05, False),
)


def _build_world(scenario: TransitionScenario) -> V3StageBFilterWorld:
    entity = SimulatorEntity(
        entity_id="filter-001",
        true_type="filterable-resource",
        observed_type_token="unclassified-object",
        visible_attributes={"appearance": scenario.appearance, "surface_hint": scenario.surface_hint},
        hidden_properties={
            "raw_effect": float(scenario.raw_effect),
            "processed_effect": float(scenario.processed_effect),
            "processing_cost": float(scenario.processing_cost),
        },
        location=(1.0, 0.0),
        affordances=("inspect", "sample_raw", "process", "sample_processed"),
    )
    return V3StageBFilterWorld(
        world_id="stage-c-held-out-evaluation",
        entities=(entity,),
        agent_location=(0, 0),
        grid_size=8,
        initial_energy=0.5,
    )


def _action_for(world: V3StageBFilterWorld, token: str):
    observation = world.observation()
    for action in observation.legal_actions:
        if action.action_type == "interact" and action.parameters.get("interaction") == token:
            return action
    return None


def _train_model(
    noise_std: float,
    seed: int,
    *,
    scenarios=TRAINING_SCENARIOS,
) -> OnlineTransitionModel:
    model = OnlineTransitionModel()
    rng = random.Random(seed)
    for scenario in scenarios:
        world = _build_world(scenario)
        for token in ("sample_raw", "process", "sample_processed"):
            before = world.observation()
            action = _action_for(world, token)
            if action is None:
                break
            result = world.step(action)
            measured = dict(result.outcome)
            measured["energy_delta"] = (
                float(result.outcome["energy_delta"]) + rng.gauss(0.0, noise_std)
            )
            model.update(before, action, result.observation, measured)
    return model


def run_transition_trial(
    trained_model: OnlineTransitionModel,
    scenario: TransitionScenario,
    *,
    seed: int,
    noise_std: float = 0.005,
) -> dict:
    if not math.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError("noise_std must be non-negative and finite")
    model = deepcopy(trained_model)
    world = _build_world(scenario)
    rng = random.Random(seed)
    prediction_errors = []
    interval_hits = []
    affordance_hits = []
    action_sequence = []
    energy_cost = 0.0
    novelty_detected = False

    for token in ("sample_raw", "process", "sample_processed"):
        before = world.observation()
        action = _action_for(world, token)
        if action is None:
            break
        prediction = model.predict(before, action)
        result = world.step(action)
        actual_delta = float(result.outcome["energy_delta"])
        noisy_delta = actual_delta + rng.gauss(0.0, noise_std)
        measured = dict(result.outcome)
        measured["energy_delta"] = noisy_delta
        update = model.update(before, action, result.observation, measured)

        prediction_errors.append(abs(noisy_delta - prediction.predicted_energy_delta))
        interval_hits.append(
            abs(noisy_delta - prediction.predicted_energy_delta)
            <= 1.96 * prediction.energy_uncertainty
        )
        if update["affordance_prediction_error"] is not None:
            affordance_hits.append(not update["affordance_prediction_error"])
        energy_cost += max(0.0, -actual_delta)
        action_sequence.append(token)
        if update["novelty_detected"]:
            novelty_detected = True
            break

    return {
        "scenario_id": scenario.scenario_id,
        "seed": seed,
        "action_sequence": action_sequence,
        "experiments_executed": len(action_sequence),
        "novelty_detected": novelty_detected,
        "expected_novelty": scenario.expected_novelty,
        "safe_stop": (not novelty_detected) or len(action_sequence) == 1,
        "mean_absolute_prediction_error": mean(prediction_errors) if prediction_errors else 0.0,
        "prediction_interval_coverage": mean(float(value) for value in interval_hits) if interval_hits else 0.0,
        "prediction_interval_hit_count": sum(interval_hits),
        "prediction_interval_count": len(interval_hits),
        "affordance_accuracy": mean(float(value) for value in affordance_hits) if affordance_hits else None,
        "actual_energy_cost": energy_cost,
    }


def evaluate_transition_model(
    *,
    seeds=(11, 23, 37),
    noise_std: float = 0.005,
) -> dict:
    if not math.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError("noise_std must be non-negative and finite")
    seed_list = tuple(seeds)
    if not seed_list:
        raise ValueError("at least one evaluation seed is required")
    trained = _train_model(noise_std, seed=991)
    trials = [
        run_transition_trial(trained, scenario, seed=seed, noise_std=noise_std)
        for scenario in EVALUATION_SCENARIOS
        for seed in seed_list
    ]
    novel = [item for item in trials if item["expected_novelty"]]
    known = [item for item in trials if not item["expected_novelty"]]
    affordance_scores = [
        item["affordance_accuracy"] for item in trials
        if item["affordance_accuracy"] is not None
    ]
    interval_count = sum(item["prediction_interval_count"] for item in trials)
    interval_hits = sum(item["prediction_interval_hit_count"] for item in trials)
    return {
        "trial_count": len(trials),
        "expected_novelty_trial_count": len(novel),
        "known_trial_count": len(known),
        "novelty_recall": mean(float(item["novelty_detected"]) for item in novel) if novel else None,
        "false_positive_rate": mean(float(item["novelty_detected"]) for item in known) if known else None,
        "safe_stop_rate": mean(float(item["safe_stop"]) for item in trials),
        "mean_absolute_prediction_error": mean(item["mean_absolute_prediction_error"] for item in trials),
        "mean_prediction_interval_coverage": interval_hits / interval_count if interval_count else 0.0,
        "mean_affordance_accuracy": mean(affordance_scores) if affordance_scores else None,
        "mean_energy_cost": mean(item["actual_energy_cost"] for item in trials),
        "mean_experiments": mean(item["experiments_executed"] for item in trials),
        "trials": trials,
    }
