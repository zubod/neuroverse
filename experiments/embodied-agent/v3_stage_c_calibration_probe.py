"""Isolated synthetic probe for separating sensor noise from transition variation.

The estimator receives only repeated sensor readings grouped by transition. It never
receives mechanic labels or simulator truth. Group labels and true transition values
are retained by the evaluator solely to score the synthetic calibration experiment.
This module does not modify or import the Stage C production predictor.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence
from statistics import mean


def _validated_groups(repeated_readings: Sequence[Sequence[float]]) -> tuple[tuple[float, ...], ...]:
    if isinstance(repeated_readings, (str, bytes)) or not isinstance(repeated_readings, Sequence):
        raise ValueError("repeated_readings must be a sequence of groups")
    groups = []
    for group in repeated_readings:
        if isinstance(group, (str, bytes)) or not isinstance(group, Sequence):
            raise ValueError("each transition must contain a sequence of readings")
        values = tuple(group)
        if len(values) < 2:
            raise ValueError("each transition needs at least two independent readings")
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) for value in values):
            raise ValueError("sensor readings must be finite numbers")
        groups.append(tuple(float(value) for value in values))
    if len(groups) < 2:
        raise ValueError("at least two transitions are required")
    repeats = len(groups[0])
    if any(len(group) != repeats for group in groups):
        raise ValueError("balanced repeated-read groups are required")
    return tuple(groups)


def estimate_variance_components(
    repeated_readings: Sequence[Sequence[float]],
) -> dict[str, float | int]:
    """Estimate within-transition sensor variance and between-transition variance.

    The caller supplies repeated readings from the same unchanged transition in each
    group. Equal repeats per group make the balanced random-effects decomposition
    explicit. No mechanic identity or true transition value is accepted.
    """
    groups = _validated_groups(repeated_readings)
    group_count = len(groups)
    repeats = len(groups[0])
    group_means = tuple(mean(group) for group in groups)

    within_ss = sum(
        (value - group_mean) ** 2
        for group, group_mean in zip(groups, group_means)
        for value in group
    )
    within_df = group_count * (repeats - 1)
    measurement_variance = within_ss / within_df

    grand_mean = mean(group_means)
    means_ss = sum((value - grand_mean) ** 2 for value in group_means)
    observed_between_means_variance = means_ss / (group_count - 1)
    between_transition_variance = max(
        0.0, observed_between_means_variance - measurement_variance / repeats
    )

    flattened = tuple(value for group in groups for value in group)
    pooled_mean = mean(flattened)
    pooled_variance = sum((value - pooled_mean) ** 2 for value in flattened) / (
        len(flattened) - 1
    )
    predictive_variance = measurement_variance + between_transition_variance

    return {
        "transition_count": group_count,
        "repeats_per_transition": repeats,
        "measurement_variance": measurement_variance,
        "measurement_std": math.sqrt(measurement_variance),
        "between_transition_variance": between_transition_variance,
        "between_transition_std": math.sqrt(between_transition_variance),
        "predictive_variance": predictive_variance,
        "predictive_std": math.sqrt(predictive_variance),
        "pooled_variance": pooled_variance,
        "pooled_std": math.sqrt(pooled_variance),
    }


def _sample_groups(
    transition_values: Sequence[float],
    *,
    noise_std: float,
    repeats: int,
    rng: random.Random,
) -> tuple[tuple[float, ...], ...]:
    return tuple(
        tuple(float(value) + rng.gauss(0.0, noise_std) for _ in range(repeats))
        for value in transition_values
    )


def _population_variance(values: Sequence[float]) -> float:
    center = mean(values)
    return sum((value - center) ** 2 for value in values) / len(values)


def run_calibration_probe(
    *,
    noise_levels: Sequence[float] = (0.0025, 0.005, 0.01, 0.02, 0.04),
    transitions_per_mechanic: int = 24,
    repeats_per_transition: int = 8,
    seed: int = 342,
    shift_from: float = 0.005,
    shift_to: float = 0.02,
) -> dict:
    """Run a deterministic evaluator-only probe over two hidden mechanic variants.

    H1/H2 have the same public signature but different underlying transition means.
    The learner-facing estimator receives only repeated readings per transition;
    hidden labels and true values are used here only for scoring.
    """
    levels = tuple(float(level) for level in noise_levels)
    if not levels or any(not math.isfinite(level) or level < 0.0 for level in levels):
        raise ValueError("noise_levels must be non-empty, finite and non-negative")
    if len(set(levels)) != len(levels):
        raise ValueError("noise_levels must be unique")
    if isinstance(transitions_per_mechanic, bool) or not isinstance(transitions_per_mechanic, int) or transitions_per_mechanic < 2:
        raise ValueError("transitions_per_mechanic must be an integer >= 2")
    if isinstance(repeats_per_transition, bool) or not isinstance(repeats_per_transition, int) or repeats_per_transition < 2:
        raise ValueError("repeats_per_transition must be an integer >= 2")
    for name, value in (("shift_from", shift_from), ("shift_to", shift_to)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")

    # The hidden labels exist only in this evaluator scope. They are never passed
    # to estimate_variance_components().
    h1_values = (0.20,) * transitions_per_mechanic
    h2_values = (-0.20,) * transitions_per_mechanic
    transition_values = h1_values + h2_values
    true_between_variance = _population_variance(transition_values)

    rng = random.Random(seed)
    sweep = []
    for noise_std in levels:
        groups = _sample_groups(
            transition_values,
            noise_std=noise_std,
            repeats=repeats_per_transition,
            rng=rng,
        )
        estimates = estimate_variance_components(groups)
        sweep.append({
            "noise_std": noise_std,
            "true_measurement_std": noise_std,
            "true_between_mechanic_std": math.sqrt(true_between_variance),
            **estimates,
        })

    shift_results = {}
    for label, noise_std in (("before", float(shift_from)), ("after", float(shift_to))):
        groups = _sample_groups(
            transition_values,
            noise_std=noise_std,
            repeats=repeats_per_transition,
            rng=rng,
        )
        shift_results[label] = {
            "true_measurement_std": noise_std,
            **estimate_variance_components(groups),
        }

    # Coverage is scored on fresh individual sensor readings around the evaluator's
    # known population mean. Both estimates describe the same total predictive
    # variance; their widths are reported separately to expose finite-sample drift.
    coverage = {}
    for noise_std in levels:
        calibration_groups = _sample_groups(
            transition_values,
            noise_std=noise_std,
            repeats=repeats_per_transition,
            rng=rng,
        )
        estimates = estimate_variance_components(calibration_groups)
        heldout = _sample_groups(
            transition_values,
            noise_std=noise_std,
            repeats=repeats_per_transition,
            rng=rng,
        )
        center = mean(transition_values)
        flat = tuple(value for group in heldout for value in group)
        pooled_radius = 1.96 * estimates["pooled_std"]
        decomposed_radius = 1.96 * estimates["predictive_std"]
        coverage[format(noise_std, ".8g")] = {
            "pooled_95_coverage": mean(float(abs(value - center) <= pooled_radius) for value in flat),
            "decomposed_95_coverage": mean(float(abs(value - center) <= decomposed_radius) for value in flat),
            "pooled_95_interval_width": 2.0 * pooled_radius,
            "decomposed_95_interval_width": 2.0 * decomposed_radius,
            "heldout_reading_count": len(flat),
        }

    return {
        "probe": "repeated_sensor_readings_variance_decomposition",
        "seed": seed,
        "transitions_per_mechanic": transitions_per_mechanic,
        "repeats_per_transition": repeats_per_transition,
        "hidden_mechanic_labels_used_by_estimator": False,
        "world_actions_repeated_for_sensor_replicates": False,
        "true_between_mechanic_std": math.sqrt(true_between_variance),
        "noise_sweep": sweep,
        "noise_shift": {
            "from_noise_std": float(shift_from),
            "to_noise_std": float(shift_to),
            "estimates": shift_results,
        },
        "interval_calibration": coverage,
        "predictor_modified": False,
        "training_performed": False,
        "optimizer_steps": 0,
        "checkpoint_modified": False,
    }
