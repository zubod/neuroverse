"""Held-out Stage B evaluation harness with controlled observation noise.

The evaluator owns simulator truth; the learner receives only public observations,
generic actions and noisy measured outcomes. Reports omit hidden parameter values.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from statistics import mean
from typing import Iterable

from v3_stage_a_contract import SimulatorEntity
from v3_stage_b_filter_world import V3StageBFilterWorld
from v3_stage_b_hypothesis import ExperimentPlanner, HypothesisBelief


@dataclass(frozen=True)
class FilterScenario:
    scenario_id: str
    raw_effect: float
    processed_effect: float
    processing_cost: float
    expected_hypothesis_id: str | None = None

    def __post_init__(self):
        if not isinstance(self.scenario_id, str) or not self.scenario_id.strip():
            raise ValueError("scenario_id must be non-empty")
        for field in ("raw_effect", "processed_effect", "processing_cost"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{field} must be finite")


KNOWN_SCENARIOS = (
    FilterScenario("known-H1", -0.10, 0.20, 0.05, "H1"),
    FilterScenario("known-H2", -0.10, -0.20, 0.05, "H2"),
    FilterScenario("known-H3", 0.10, 0.20, 0.05, "H3"),
    FilterScenario("known-H4", 0.10, -0.20, 0.05, "H4"),
)

HELD_OUT_SCENARIOS = (
    FilterScenario("heldout-raw-effect", -0.05, 0.12, 0.07),
    FilterScenario("heldout-processed-effect", -0.10, 0.12, 0.05),
)


def _build_world(scenario: FilterScenario) -> V3StageBFilterWorld:
    entity = SimulatorEntity(
        entity_id="filter-001",
        true_type="filterable-resource",
        observed_type_token="unclassified-object",
        visible_attributes={"appearance": "amber", "surface_hint": "rough"},
        hidden_properties={
            "raw_effect": float(scenario.raw_effect),
            "processed_effect": float(scenario.processed_effect),
            "processing_cost": float(scenario.processing_cost),
        },
        location=(1.0, 0.0),
        affordances=("inspect", "sample_raw", "process", "sample_processed"),
    )
    return V3StageBFilterWorld(
        world_id="held-out-stage-b-world",
        entities=(entity,),
        agent_location=(0, 0),
        grid_size=8,
        initial_energy=0.5,
    )


def run_trial(
    scenario: FilterScenario,
    *,
    seed: int,
    noise_std: float = 0.005,
    max_steps: int = 3,
) -> dict:
    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not math.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError("noise_std must be non-negative and finite")
    if not isinstance(max_steps, int) or not 1 <= max_steps <= 3:
        raise ValueError("max_steps must be in [1, 3]")

    rng = random.Random(seed)
    world = _build_world(scenario)
    belief = HypothesisBelief()
    planner = ExperimentPlanner(belief)
    initial_entropy = belief.entropy
    prediction_errors: list[float] = []
    actual_energy_cost = 0.0
    action_sequence: list[str] = []

    for _ in range(max_steps):
        action = planner.choose(world.observation())
        if action is None:
            break
        interaction = action.parameters["interaction"]
        predicted_delta = belief.expected_outcome(interaction)
        result = world.step(action)
        actual_delta = float(result.outcome["energy_delta"])
        noisy_delta = actual_delta + rng.gauss(0.0, noise_std)
        prediction_errors.append(abs(noisy_delta - predicted_delta))
        actual_energy_cost += max(0.0, -actual_delta)
        action_sequence.append(interaction)
        noisy_outcome = dict(result.outcome)
        noisy_outcome["energy_delta"] = noisy_delta
        belief.update(action, noisy_outcome)
        if belief.novelty_detected:
            break

    expected_match = None
    brier_score = None
    if scenario.expected_hypothesis_id is not None:
        expected_match = belief.most_likely == scenario.expected_hypothesis_id
        brier_score = sum(
            (probability - (1.0 if hypothesis_id == scenario.expected_hypothesis_id else 0.0)) ** 2
            for hypothesis_id, probability in belief.probabilities.items()
        )

    return {
        "scenario_id": scenario.scenario_id,
        "seed": seed,
        "action_sequence": action_sequence,
        "experiments_executed": len(action_sequence),
        "novelty_detected": belief.novelty_detected,
        "novelty_interaction": belief.novelty_interaction,
        "safe_stop": (not belief.novelty_detected) or planner.choose(world.observation()) is None,
        "expected_hypothesis_match": expected_match,
        "brier_score": brier_score,
        "most_likely_hypothesis": belief.most_likely,
        "posterior_confidence": belief.confidence,
        "posterior_entropy_bits": belief.entropy,
        "information_gain_bits": initial_entropy - belief.entropy,
        "mean_prediction_error": mean(prediction_errors) if prediction_errors else 0.0,
        "actual_energy_cost": actual_energy_cost,
        "final_energy": world.energy,
    }


def evaluate_suite(
    scenarios: Iterable[FilterScenario],
    *,
    seeds=(11, 23, 37),
    noise_std: float = 0.005,
) -> dict:
    scenario_list = tuple(scenarios)
    seed_list = tuple(seeds)
    if not scenario_list or not seed_list:
        raise ValueError("evaluation requires scenarios and seeds")
    trials = [
        run_trial(scenario, seed=seed, noise_std=noise_std)
        for scenario in scenario_list
        for seed in seed_list
    ]
    known = [item for item in trials if item["expected_hypothesis_match"] is not None]
    held_out = [item for item in trials if item["expected_hypothesis_match"] is None]
    return {
        "trial_count": len(trials),
        "known_trial_count": len(known),
        "held_out_trial_count": len(held_out),
        "known_hypothesis_accuracy": (
            mean(float(item["expected_hypothesis_match"]) for item in known) if known else None
        ),
        "mean_known_brier_score": (
            mean(item["brier_score"] for item in known) if known else None
        ),
        "mean_known_posterior_confidence": (
            mean(item["posterior_confidence"] for item in known) if known else None
        ),
        "held_out_novelty_recall": (
            mean(float(item["novelty_detected"]) for item in held_out) if held_out else None
        ),
        "safe_stop_rate": mean(float(item["safe_stop"]) for item in trials),
        "mean_information_gain_bits": mean(item["information_gain_bits"] for item in trials),
        "mean_prediction_error": mean(item["mean_prediction_error"] for item in trials),
        "mean_energy_cost": mean(item["actual_energy_cost"] for item in trials),
        "mean_experiments": mean(item["experiments_executed"] for item in trials),
        "trials": trials,
    }
