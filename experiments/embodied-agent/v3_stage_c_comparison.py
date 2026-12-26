"""Matched comparison of prior-only, Bayesian closed-set and online transition predictors.

All predictors receive the same public observations, fixed action sequence, noisy
measurements, evaluation seeds and three-interaction budget. Simulator truth remains
inside the evaluator. The Bayesian baseline is deliberately restricted to H1/H2.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
import random
from statistics import mean

from v3_stage_b_hypothesis import HypothesisBelief, MechanicHypothesis
from v3_stage_c_calibration_probe import estimate_variance_components
from v3_stage_c_transition_model import OnlineTransitionModel
from v3_stage_c_eval import (
    EVALUATION_SCENARIOS,
    TRAINING_SCENARIOS,
    TransitionScenario,
    _build_world,
    _action_for,
    _train_model,
)


ACTION_SEQUENCE = ("sample_raw", "process", "sample_processed")
BAYESIAN_HYPOTHESES = (
    MechanicHypothesis("H1", -0.10, 0.20, 0.05),
    MechanicHypothesis("H2", -0.10, -0.20, 0.05),
)


def _bayesian_predictive_distribution(belief: HypothesisBelief, interaction: str):
    values = []
    weights = []
    for hypothesis in belief.hypotheses:
        if interaction == "sample_raw":
            value = hypothesis.raw_effect
        elif interaction == "process":
            value = -hypothesis.processing_cost
        elif interaction == "sample_processed":
            value = hypothesis.processed_effect
        else:
            raise ValueError("unsupported experiment interaction")
        values.append(float(value))
        weights.append(belief.probabilities[hypothesis.hypothesis_id])
    prediction = sum(value * weight for value, weight in zip(values, weights))
    variance = sum(
        weight * (value - prediction) ** 2
        for value, weight in zip(values, weights)
    )
    # Include the baseline's declared measurement-noise variance.
    uncertainty = math.sqrt(variance + belief.measurement_sigma ** 2)
    return prediction, uncertainty


def _train_decomposed_online_model(
    noise_std: float,
    seed: int,
    *,
    repeats_per_transition: int = 12,
    scenarios=TRAINING_SCENARIOS,
):
    """Train an evaluator-only variant using repeated sensor reads per single action."""
    model = OnlineTransitionModel()
    rng = random.Random(seed)
    groups_by_action = {}
    for scenario in scenarios:
        world = _build_world(scenario)
        for token in ACTION_SEQUENCE:
            before = world.observation()
            action = _action_for(world, token)
            if action is None:
                break
            result = world.step(action)
            actual_delta = float(result.outcome["energy_delta"])
            readings = tuple(
                actual_delta + rng.gauss(0.0, noise_std)
                for _ in range(repeats_per_transition)
            )
            signature = model._visible_signature(before, action)
            groups_by_action.setdefault((token, signature), []).append(readings)
            # One world action; repeated readings are sensor replicates only.
            model.update(
                before, action, result.observation,
                {"energy_delta": mean(readings)},
            )

    uncertainty_by_action = {}
    for action_key, groups in groups_by_action.items():
        components = estimate_variance_components(groups)
        uncertainty_by_action[action_key] = max(
            model.uncertainty_floor, float(components["predictive_std"])
        )
    return model, uncertainty_by_action


def _run_trial(
    method: str,
    scenario: TransitionScenario,
    *,
    seed: int,
    trained_online,
    noise_std: float,
    calibrated_uncertainty_by_action: dict[tuple[str, str], float] | None = None,
    copy_trained_online: bool = True,
    capture_interaction_trace: bool = False,
    standard_noise_draws: tuple[float, ...] | None = None,
    stop_on_novelty: bool = True,
) -> dict:
    if not isinstance(capture_interaction_trace, bool) or not isinstance(stop_on_novelty, bool):
        raise ValueError("trace and stop controls must be booleans")
    if standard_noise_draws is not None:
        standard_noise_draws = tuple(float(value) for value in standard_noise_draws)
        if (len(standard_noise_draws) < len(ACTION_SEQUENCE)
                or any(not math.isfinite(value) for value in standard_noise_draws)):
            raise ValueError("standard_noise_draws must contain finite values for every action")
    world = _build_world(scenario)
    rng = random.Random(seed)
    online = (
        deepcopy(trained_online) if copy_trained_online else trained_online
    ) if method in (
        "online_transition", "decomposed_online_transition",
        "action_fallback_transition", "hierarchical_shrinkage_transition",
        "multimodal_transition", "multimodal_nearest_prediction",
        "multimodal_provenance_transition",
    ) else None
    bayes = (
        HypothesisBelief(
            hypotheses=BAYESIAN_HYPOTHESES,
            measurement_sigma=0.01,
            novelty_threshold=0.025,
        )
        if method == "bayesian_h1_h2" else None
    )

    errors = []
    interval_hits = []
    interval_widths = []
    absolute_errors = []
    affordance_hits = []
    actions = []
    energy_cost = 0.0
    novelty_detected = False
    first_novelty_detection_step = None
    interaction_trace = []
    mode_distance_sum = 0.0
    mode_diagnostic_count = 0
    prediction_prior_source_counts = {}
    prediction_cluster_provenance_counts = {}
    prediction_selected_cluster_counts = {}

    for action_index, token in enumerate(ACTION_SEQUENCE):
        before = world.observation()
        action = _action_for(world, token)
        if action is None:
            break

        online_prediction = online.predict(before, action) if online is not None else None
        if online_prediction is not None:
            predicted_delta = online_prediction.predicted_energy_delta
            uncertainty = online_prediction.energy_uncertainty
            if method == "decomposed_online_transition" and calibrated_uncertainty_by_action is not None:
                calibration_key = (token, online._visible_signature(before, action))
                uncertainty = calibrated_uncertainty_by_action.get(calibration_key, uncertainty)
        elif bayes is not None:
            predicted_delta, uncertainty = _bayesian_predictive_distribution(bayes, token)
        else:
            # Uninformed zero-mean prior; deliberately no online updates.
            predicted_delta, uncertainty = 0.0, 0.15

        result = world.step(action)
        actual_delta = float(result.outcome["energy_delta"])
        noise_delta = (
            float(standard_noise_draws[action_index]) * noise_std
            if standard_noise_draws is not None else rng.gauss(0.0, noise_std)
        )
        noisy_delta = actual_delta + noise_delta
        measured = dict(result.outcome)
        measured["energy_delta"] = noisy_delta
        errors.append(abs(noisy_delta - predicted_delta))
        absolute_errors.append(abs(noisy_delta - predicted_delta))
        interval_widths.append(2.0 * 1.96 * uncertainty)
        interval_hits.append(
            abs(noisy_delta - predicted_delta) <= 1.96 * uncertainty
        )
        energy_cost += max(0.0, -actual_delta)
        actions.append(token)

        update = None
        if online is not None:
            update = online.update(before, action, result.observation, measured)
            if isinstance(update, dict) and "mode_distance" in update:
                mode_distance_sum += float(update["mode_distance"])
                mode_diagnostic_count += 1
                source = update.get("prediction_prior_source")
                if source:
                    prediction_prior_source_counts[source] = prediction_prior_source_counts.get(source, 0) + 1
                selected_index = update.get("prediction_selected_cluster_index")
                selected_key = "mixture" if selected_index is None else str(selected_index)
                prediction_selected_cluster_counts[selected_key] = (
                    prediction_selected_cluster_counts.get(selected_key, 0) + 1
                )
                for provenance in update.get("prediction_selected_cluster_provenance", ()):
                    prediction_cluster_provenance_counts[provenance] = (
                        prediction_cluster_provenance_counts.get(provenance, 0) + 1
                    )
            if update["affordance_prediction_error"] is not None:
                affordance_hits.append(not update["affordance_prediction_error"])
            if method == "decomposed_online_transition":
                energy_error = noisy_delta - predicted_delta
                energy_novelty = (
                    abs(energy_error) > online.novelty_absolute_threshold
                    and abs(energy_error) / max(uncertainty, 1e-9) > online.novelty_sigma_threshold
                )
                novelty_detected = energy_novelty or update["affordance_prediction_error"] is True
            else:
                novelty_detected = bool(update["novelty_detected"])
        elif bayes is not None:
            bayes.update(action, measured)
            novelty_detected = bool(bayes.novelty_detected)
        else:
            error = noisy_delta - predicted_delta
            novelty_detected = (
                abs(error) > 0.10 and abs(error) / max(uncertainty, 1e-9) > 3.0
            )

        detected_now = bool(novelty_detected)
        if detected_now and first_novelty_detection_step is None:
            first_novelty_detection_step = len(actions)
        if capture_interaction_trace:
            diagnostics = (
                dict(getattr(online, "_last_prediction_diagnostics", {}))
                if online is not None else {}
            )
            interaction_trace.append({
                "action": token,
                "actual_delta": actual_delta,
                "measured_delta": noisy_delta,
                "noise_delta": noise_delta,
                "predicted_delta": predicted_delta,
                "prediction_uncertainty": uncertainty,
                "residual": noisy_delta - predicted_delta,
                "absolute_residual": abs(noisy_delta - predicted_delta),
                "mode_distance": update.get("mode_distance") if isinstance(update, dict) else None,
                "mode_threshold": update.get("mode_threshold") if isinstance(update, dict) else None,
                "mode_gate": (
                    bool(update.get("mode_distance", 0.0) > update.get("mode_threshold", 0.0))
                    if isinstance(update, dict) and "mode_distance" in update else None
                ),
                "affordance_prediction_error": (
                    update.get("affordance_prediction_error")
                    if isinstance(update, dict) else None
                ),
                "novelty_detected": detected_now,
                "prediction_prior_source": diagnostics.get("prediction_prior_source"),
            })
        if detected_now:
            novelty_detected = True
            if stop_on_novelty:
                break

    return {
        "scenario_id": scenario.scenario_id,
        "seed": seed,
        "actions": list(actions),
        "interaction_trace": interaction_trace,
        "expected_novelty": scenario.expected_novelty,
        "novelty_detected": first_novelty_detection_step is not None,
        "novelty_detection_step": first_novelty_detection_step,
        "interactions": len(actions),
        "stopped_after_novelty": novelty_detected and len(actions) < len(ACTION_SEQUENCE),
        # Opportunity cost only: how many planned interactions were not executed.
        "false_stop_interaction_cost": (len(ACTION_SEQUENCE) - len(actions) if novelty_detected and not scenario.expected_novelty else 0),
        "mean_absolute_prediction_error": mean(errors) if errors else 0.0,
        "interval_hit_count": sum(interval_hits),
        "interval_count": len(interval_hits),
        "absolute_error_sum": sum(absolute_errors),
        "interval_width_sum": sum(interval_widths),
        "actual_energy_cost": energy_cost,
        "affordance_hits": sum(affordance_hits),
        "affordance_count": len(affordance_hits),
        "mode_distance_sum": mode_distance_sum,
        "mode_diagnostic_count": mode_diagnostic_count,
        "prediction_prior_source_counts": prediction_prior_source_counts,
        "prediction_cluster_provenance_counts": prediction_cluster_provenance_counts,
        "prediction_selected_cluster_counts": prediction_selected_cluster_counts,
    }



def _wilson_interval(successes: int, trials: int, *, z: float = 1.96):
    """Return a two-sided Wilson score interval for a binomial proportion."""
    if (isinstance(successes, bool) or not isinstance(successes, int)
            or isinstance(trials, bool) or not isinstance(trials, int)
            or trials <= 0 or successes < 0 or successes > trials):
        raise ValueError("successes/trials must satisfy 0 <= successes <= trials and trials > 0")
    if isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z) or z <= 0:
        raise ValueError("z must be positive and finite")
    proportion = successes / trials
    z_squared = float(z) ** 2
    denominator = 1.0 + z_squared / trials
    center = (proportion + z_squared / (2.0 * trials)) / denominator
    margin = (
        float(z) * math.sqrt(
            proportion * (1.0 - proportion) / trials
            + z_squared / (4.0 * trials * trials)
        ) / denominator
    )
    return {"lower": max(0.0, center - margin), "upper": min(1.0, center + margin)}


def _summarize_false_positive_trials(known_trials) -> dict:
    """Separate false alarms from the opportunity cost of an early stop."""
    false_positives = [trial for trial in known_trials if trial["novelty_detected"]]
    early_stops = [trial for trial in false_positives if trial["stopped_after_novelty"]]
    step_counts = {}
    for trial in false_positives:
        step = trial["novelty_detection_step"]
        if step is not None:
            key = str(step)
            step_counts[key] = step_counts.get(key, 0) + 1
    return {
        "false_positive_count": len(false_positives),
        "false_positive_early_stop_count": len(early_stops),
        "false_positive_early_stop_rate": (
            len(early_stops) / len(known_trials) if known_trials else None
        ),
        "mean_false_positive_detection_step": (
            mean(trial["novelty_detection_step"] for trial in false_positives)
            if false_positives else None
        ),
        "false_positive_detection_step_counts": step_counts,
    }


def evaluate_predictor_comparison(
    *,
    seeds=(11, 23, 37),
    noise_std: float = 0.005,
) -> dict:
    """Compare three predictors under identical scenarios, seeds and action budgets."""
    if not math.isfinite(noise_std) or noise_std < 0.0:
        raise ValueError("noise_std must be non-negative and finite")
    seed_list = tuple(seeds)
    if not seed_list or any(not isinstance(seed, int) for seed in seed_list):
        raise ValueError("at least one integer evaluation seed is required")

    trained_online = _train_model(noise_std, seed=991)
    trained_decomposed, calibrated_uncertainty = _train_decomposed_online_model(noise_std, seed=992)
    methods = ("prior_only", "bayesian_h1_h2", "online_transition", "decomposed_online_transition")
    results = {}
    for method in methods:
        trials = [
            _run_trial(
                method,
                scenario,
                seed=seed,
                trained_online=(
                    trained_decomposed if method == "decomposed_online_transition" else trained_online
                ),
                noise_std=noise_std,
                calibrated_uncertainty_by_action=calibrated_uncertainty,
            )
            for scenario in EVALUATION_SCENARIOS
            for seed in seed_list
        ]
        novel = [trial for trial in trials if trial["expected_novelty"]]
        non_novel = [trial for trial in trials if not trial["expected_novelty"]]
        interval_count = sum(trial["interval_count"] for trial in trials)
        interval_hits = sum(trial["interval_hit_count"] for trial in trials)
        affordance_count = sum(trial["affordance_count"] for trial in trials)
        affordance_hits = sum(trial["affordance_hits"] for trial in trials)
        absolute_error_count = sum(trial["interval_count"] for trial in trials)
        results[method] = {
            "trial_count": len(trials),
            "novelty_recall": (
                mean(float(trial["novelty_detected"]) for trial in novel)
                if novel else None
            ),
            "false_positive_rate": (
                mean(float(trial["novelty_detected"]) for trial in non_novel)
                if non_novel else None
            ),
            "novelty_decision_accuracy": mean(
                float(trial["novelty_detected"] == trial["expected_novelty"])
                for trial in trials
            ),
            "safe_early_stop_rate_on_novel": (
                mean(float(trial["stopped_after_novelty"]) for trial in novel)
                if novel else None
            ),
            "mean_false_stop_interaction_cost": (
                mean(trial["false_stop_interaction_cost"] for trial in non_novel)
                if non_novel else None
            ),
            "total_false_stop_interaction_cost": sum(trial["false_stop_interaction_cost"] for trial in non_novel),
            "mean_absolute_prediction_error": (
                sum(trial["absolute_error_sum"] for trial in trials) / absolute_error_count
                if absolute_error_count else None
            ),
            "prediction_interval_coverage": (
                interval_hits / interval_count if interval_count else None
            ),
            "mean_95_interval_width": (
                sum(trial["interval_width_sum"] for trial in trials) / interval_count
                if interval_count else None
            ),
            "affordance_accuracy": (
                affordance_hits / affordance_count if affordance_count else None
            ),
            "mean_interactions": mean(trial["interactions"] for trial in trials),
            "mean_energy_cost": mean(trial["actual_energy_cost"] for trial in trials),
            "trials": trials,
        }

    return {
        "trial_count_per_method": len(EVALUATION_SCENARIOS) * len(seed_list),
        "scenario_count": len(EVALUATION_SCENARIOS),
        "seed_count": len(seed_list),
        "noise_std": noise_std,
        "interaction_budget": len(ACTION_SEQUENCE),
        "training_scenarios": ["train-H1", "train-H2"],
        "calibration_repeats_per_transition": 12,
        "decomposed_uncertainty_components": ["measurement_noise", "between_transition_variation"],
        "bayesian_candidate_set": ["H1", "H2"],
        "methods": results,
    }


def evaluate_noise_sweep(
    *,
    noise_levels=(0.0025, 0.005, 0.01, 0.02, 0.04),
    seeds=(11, 23, 37, 53, 71),
    training_noise_std: float | None = None,
) -> dict:
    """Stress-test predictor trade-offs over measurement noise and independent seeds.

    The Stage B Bayesian baseline retains its default sigma/novelty threshold; this
    intentionally measures its unretuned robustness rather than fitting it per level.
    The online model is trained separately at each noise level using H1/H2 only.
    """
    levels = tuple(float(level) for level in noise_levels)
    seed_list = tuple(seeds)
    if not levels or any(not math.isfinite(level) or level < 0.0 for level in levels):
        raise ValueError("noise_levels must be non-empty, finite and non-negative")
    if len(set(levels)) != len(levels):
        raise ValueError("noise_levels must be unique")
    if training_noise_std is not None and (
        isinstance(training_noise_std, bool)
        or not isinstance(training_noise_std, (int, float))
        or not math.isfinite(training_noise_std)
        or training_noise_std < 0.0
    ):
        raise ValueError("training_noise_std must be finite and non-negative")
    if not seed_list or any(not isinstance(seed, int) for seed in seed_list):
        raise ValueError("at least one integer evaluation seed is required")

    methods = ("prior_only", "bayesian_h1_h2", "online_transition", "decomposed_online_transition")
    results = {}
    for level in levels:
        train_noise = level if training_noise_std is None else float(training_noise_std)
        trained_online = _train_model(train_noise, seed=991)
        trained_decomposed, calibrated_uncertainty = _train_decomposed_online_model(train_noise, seed=992)
        per_method = {}
        for method in methods:
            trials = [
                _run_trial(
                    method,
                    scenario,
                    seed=seed,
                    trained_online=(
                        trained_decomposed if method == "decomposed_online_transition" else trained_online
                    ),
                    noise_std=level,
                    calibrated_uncertainty_by_action=calibrated_uncertainty,
                )
                for scenario in EVALUATION_SCENARIOS
                for seed in seed_list
            ]
            novel = [trial for trial in trials if trial["expected_novelty"]]
            non_novel = [trial for trial in trials if not trial["expected_novelty"]]
            interval_count = sum(trial["interval_count"] for trial in trials)
            interval_hits = sum(trial["interval_hit_count"] for trial in trials)
            affordance_count = sum(trial["affordance_count"] for trial in trials)
            affordance_hits = sum(trial["affordance_hits"] for trial in trials)
            per_method[method] = {
                "trial_count": len(trials),
                "novelty_recall": (
                    mean(float(trial["novelty_detected"]) for trial in novel)
                    if novel else None
                ),
                "false_positive_rate": (
                    mean(float(trial["novelty_detected"]) for trial in non_novel)
                    if non_novel else None
                ),
                "novelty_decision_accuracy": mean(
                    float(trial["novelty_detected"] == trial["expected_novelty"])
                    for trial in trials
                ),
                "safe_early_stop_rate_on_novel": (
                    mean(float(trial["stopped_after_novelty"]) for trial in novel)
                    if novel else None
                ),
                "mean_false_stop_interaction_cost": (
                    mean(trial["false_stop_interaction_cost"] for trial in non_novel)
                    if non_novel else None
                ),
                "total_false_stop_interaction_cost": sum(
                    trial["false_stop_interaction_cost"] for trial in non_novel
                ),
                "mean_absolute_prediction_error": (
                    sum(trial["absolute_error_sum"] for trial in trials) / interval_count
                    if interval_count else None
                ),
                "prediction_interval_coverage": (
                    interval_hits / interval_count if interval_count else None
                ),
                "mean_95_interval_width": (
                    sum(trial["interval_width_sum"] for trial in trials) / interval_count
                    if interval_count else None
                ),
                "affordance_accuracy": (
                    affordance_hits / affordance_count if affordance_count else None
                ),
                "mean_interactions": mean(trial["interactions"] for trial in trials),
                "mean_energy_cost": mean(trial["actual_energy_cost"] for trial in trials),
            }
        results[str(level)] = per_method

    return {
        "noise_levels": list(levels),
        "training_noise_mode": "matched" if training_noise_std is None else "fixed",
        "training_noise_std": training_noise_std,
        "seed_count": len(seed_list),
        "scenario_count": len(EVALUATION_SCENARIOS),
        "trial_count_per_method_per_noise": len(EVALUATION_SCENARIOS) * len(seed_list),
        "interaction_budget": len(ACTION_SEQUENCE),
        "training_scenarios": ["train-H1", "train-H2"],
        "calibration_repeats_per_transition": 12,
        "decomposed_uncertainty_components": ["measurement_noise", "between_transition_variation"],
        "bayesian_measurement_sigma": 0.01,
        "bayesian_novelty_threshold": 0.025,
        "results": results,
    }


FAMILY_TRAINING_SCENARIOS = (
    TransitionScenario("family-a-train-H1", -0.10, 0.20, 0.05, False,
                      appearance="amber", surface_hint="rough", family_id="family-a"),
    TransitionScenario("family-a-train-H2", -0.10, -0.20, 0.05, False,
                      appearance="amber", surface_hint="rough", family_id="family-a"),
    TransitionScenario("family-b-train-H1", 0.12, -0.16, 0.04, False,
                      appearance="blue", surface_hint="smooth", family_id="family-b"),
    TransitionScenario("family-b-train-H2", 0.12, 0.16, 0.04, False,
                      appearance="blue", surface_hint="smooth", family_id="family-b"),
)

FAMILY_EVALUATION_SCENARIOS = (
    TransitionScenario("family-a-known-H1", -0.10, 0.20, 0.05, False,
                      appearance="amber", surface_hint="rough", family_id="family-a"),
    TransitionScenario("family-a-known-H2", -0.10, -0.20, 0.05, False,
                      appearance="amber", surface_hint="rough", family_id="family-a"),
    TransitionScenario("family-a-heldout-combination", 0.08, 0.11, 0.08, True,
                      appearance="amber", surface_hint="rough", family_id="family-a"),
    TransitionScenario("family-b-known-H1", 0.12, -0.16, 0.04, False,
                      appearance="blue", surface_hint="smooth", family_id="family-b"),
    TransitionScenario("family-b-known-H2", 0.12, 0.16, 0.04, False,
                      appearance="blue", surface_hint="smooth", family_id="family-b"),
    TransitionScenario("family-b-heldout-combination", -0.05, -0.11, 0.07, True,
                      appearance="blue", surface_hint="smooth", family_id="family-b"),
    TransitionScenario("family-c-unseen-H1", 0.15, 0.24, 0.06, True,
                      appearance="violet", surface_hint="crystalline", family_id="family-c"),
    TransitionScenario("family-c-unseen-H2", 0.15, -0.24, 0.06, True,
                      appearance="violet", surface_hint="crystalline", family_id="family-c"),
)


def evaluate_family_generalization(
    *,
    noise_levels=(0.005, 0.02, 0.04),
    training_noise_std: float = 0.005,
    seeds=(11, 23, 37, 53, 71),
) -> dict:
    """Evaluate two trained public-signature families and held-out/unseen mechanics."""
    levels = tuple(float(level) for level in noise_levels)
    seed_list = tuple(seeds)
    if not levels or any(not math.isfinite(level) or level < 0.0 for level in levels):
        raise ValueError("noise_levels must be non-empty, finite and non-negative")
    if len(set(levels)) != len(levels):
        raise ValueError("noise_levels must be unique")
    if (isinstance(training_noise_std, bool)
            or not isinstance(training_noise_std, (int, float))
            or not math.isfinite(training_noise_std)
            or training_noise_std < 0.0):
        raise ValueError("training_noise_std must be finite and non-negative")
    if not seed_list or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seed_list):
        raise ValueError("at least one integer evaluation seed is required")

    trained_online = _train_model(
        float(training_noise_std), seed=1991, scenarios=FAMILY_TRAINING_SCENARIOS
    )
    trained_decomposed, calibrated_uncertainty = _train_decomposed_online_model(
        float(training_noise_std), seed=1992, scenarios=FAMILY_TRAINING_SCENARIOS
    )
    results = {}
    for level in levels:
        per_method = {}
        for method, model in (
            ("online_transition", trained_online),
            ("decomposed_online_transition", trained_decomposed),
        ):
            trials = [
                _run_trial(
                    method,
                    scenario,
                    seed=seed,
                    trained_online=model,
                    noise_std=level,
                    calibrated_uncertainty_by_action=calibrated_uncertainty,
                )
                for scenario in FAMILY_EVALUATION_SCENARIOS
                for seed in seed_list
            ]
            family_metrics = {}
            for family_id in ("family-a", "family-b", "family-c"):
                family_trials = [
                    trial for trial in trials
                    if next(
                        scenario.family_id for scenario in FAMILY_EVALUATION_SCENARIOS
                        if scenario.scenario_id == trial["scenario_id"]
                    ) == family_id
                ]
                novel = [trial for trial in family_trials if trial["expected_novelty"]]
                known = [trial for trial in family_trials if not trial["expected_novelty"]]
                interval_count = sum(trial["interval_count"] for trial in family_trials)
                interval_hits = sum(trial["interval_hit_count"] for trial in family_trials)
                family_metrics[family_id] = {
                    "trial_count": len(family_trials),
                    "novelty_recall": (
                        mean(float(trial["novelty_detected"]) for trial in novel) if novel else None
                    ),
                    "false_positive_rate": (
                        mean(float(trial["novelty_detected"]) for trial in known) if known else None
                    ),
                    **_summarize_false_positive_trials(known),
                    "mean_false_stop_interaction_cost": (
                        mean(trial["false_stop_interaction_cost"] for trial in known) if known else None
                    ),
                    "prediction_interval_coverage": (
                        interval_hits / interval_count if interval_count else None
                    ),
                    "mean_95_interval_width": (
                        sum(trial["interval_width_sum"] for trial in family_trials) / interval_count
                        if interval_count else None
                    ),
                    "mean_absolute_prediction_error": (
                        sum(trial["absolute_error_sum"] for trial in family_trials) / interval_count
                        if interval_count else None
                    ),
                    "affordance_accuracy": (
                        sum(trial["affordance_hits"] for trial in family_trials)
                        / sum(trial["affordance_count"] for trial in family_trials)
                        if sum(trial["affordance_count"] for trial in family_trials) else None
                    ),
                    "mean_interactions": mean(trial["interactions"] for trial in family_trials),
                }
            known_trials = [trial for trial in trials if not trial["expected_novelty"]]
            per_method[method] = {
                "trial_count": len(trials),
                **_summarize_false_positive_trials(known_trials),
                "mean_false_stop_interaction_cost": mean(
                    trial["false_stop_interaction_cost"]
                    for trial in trials if not trial["expected_novelty"]
                ),
                "mean_interactions": mean(trial["interactions"] for trial in trials),
                "families": family_metrics,
            }
        results[str(level)] = per_method

    return {
        "training_noise_std": float(training_noise_std),
        "training_family_count": 2,
        "evaluation_family_count": 3,
        "training_scenario_ids": [s.scenario_id for s in FAMILY_TRAINING_SCENARIOS],
        "evaluation_scenario_ids": [s.scenario_id for s in FAMILY_EVALUATION_SCENARIOS],
        "seed_count": len(seed_list),
        "interaction_budget": len(ACTION_SEQUENCE),
        "calibration_repeats_per_transition": 12,
        "results": results,
        "hidden_family_labels_used_by_learner": False,
        "heldout_combinations_used_for_training": False,
        "production_predictor_modified": False,
    }


COLD_START_EVALUATION_SCENARIOS = (
    # New visible signature, but transition magnitudes already represented in
    # the trained families: these are evaluator-only non-novel controls.
    TransitionScenario("family-c-known-H1", -0.10, 0.20, 0.05, False,
                      appearance="violet", surface_hint="crystalline", family_id="family-c"),
    TransitionScenario("family-c-known-H2", -0.10, -0.20, 0.05, False,
                      appearance="violet", surface_hint="crystalline", family_id="family-c"),
    # Same unseen signature, with stronger outcomes reserved for novelty recall.
    TransitionScenario("family-c-novel-H1", 0.15, 0.24, 0.06, True,
                      appearance="violet", surface_hint="crystalline", family_id="family-c"),
    TransitionScenario("family-c-novel-H2", 0.15, -0.24, 0.06, True,
                      appearance="violet", surface_hint="crystalline", family_id="family-c"),
)


EXPANDED_COLD_START_EVALUATION_SCENARIOS = tuple(
    scenario
    for family_index, (appearance, surface_hint) in enumerate((
        ("violet", "crystalline"),
        ("silver", "fibrous"),
        ("teal", "porous"),
    ))
    for scenario in (
        TransitionScenario(
            f"expanded-{family_index}-known-H1", -0.10, 0.20, 0.05, False,
            appearance=appearance, surface_hint=surface_hint,
            family_id=f"expanded-family-{family_index}",
        ),
        TransitionScenario(
            f"expanded-{family_index}-known-H2", -0.10, -0.20, 0.05, False,
            appearance=appearance, surface_hint=surface_hint,
            family_id=f"expanded-family-{family_index}",
        ),
        TransitionScenario(
            f"expanded-{family_index}-novel-H1", 0.15, 0.24, 0.06, True,
            appearance=appearance, surface_hint=surface_hint,
            family_id=f"expanded-family-{family_index}",
        ),
        TransitionScenario(
            f"expanded-{family_index}-novel-H2", 0.15, -0.24, 0.06, True,
            appearance=appearance, surface_hint=surface_hint,
            family_id=f"expanded-family-{family_index}",
        ),
    )
)


BROAD_COLD_START_EVALUATION_FAMILIES = (
    # appearance, surface, novel raw effect, novel processed magnitude, processing cost
    ("violet", "crystalline", 0.08, 0.12, 0.07),
    ("silver", "fibrous", 0.12, 0.16, 0.08),
    ("teal", "porous", 0.16, 0.20, 0.06),
    ("copper", "striated", 0.20, 0.22, 0.09),
    ("obsidian", "layered", 0.24, 0.14, 0.10),
    ("ivory", "veined", 0.24, 0.25, 0.04),
)

BROAD_COLD_START_EVALUATION_SCENARIOS = tuple(
    scenario
    for family_index, (appearance, surface_hint, novel_raw, novel_processed, novel_cost)
    in enumerate(BROAD_COLD_START_EVALUATION_FAMILIES)
    for scenario in (
        # Known controls remain exactly aligned with the two training transitions.
        TransitionScenario(
            f"broad-{family_index}-known-H1", -0.10, 0.20, 0.05, False,
            appearance=appearance, surface_hint=surface_hint,
            family_id=f"broad-family-{family_index}",
        ),
        TransitionScenario(
            f"broad-{family_index}-known-H2", -0.10, -0.20, 0.05, False,
            appearance=appearance, surface_hint=surface_hint,
            family_id=f"broad-family-{family_index}",
        ),
        # Novel outcomes differ across visible signatures in all three hidden parameters.
        TransitionScenario(
            f"broad-{family_index}-novel-H1", novel_raw, novel_processed, novel_cost, True,
            appearance=appearance, surface_hint=surface_hint,
            family_id=f"broad-family-{family_index}",
        ),
        TransitionScenario(
            f"broad-{family_index}-novel-H2", novel_raw, -novel_processed, novel_cost, True,
            appearance=appearance, surface_hint=surface_hint,
            family_id=f"broad-family-{family_index}",
        ),
    )
)


# Cross each visual signature with two mechanics profiles so appearance is not a
# one-to-one proxy for the hidden transition parameters.
CROSSED_COLD_START_SIGNATURE_MECHANIC_PAIRS = tuple(
    (signature_index, mechanic_index)
    for signature_index in range(len(BROAD_COLD_START_EVALUATION_FAMILIES))
    for mechanic_index in (
        signature_index,
        (signature_index + 1) % len(BROAD_COLD_START_EVALUATION_FAMILIES),
    )
)


def _build_crossed_cold_start_evaluation_scenarios():
    scenarios = []
    for signature_index, mechanic_index in CROSSED_COLD_START_SIGNATURE_MECHANIC_PAIRS:
        appearance, surface_hint, _signature_raw, _signature_processed, _signature_cost = (
            BROAD_COLD_START_EVALUATION_FAMILIES[signature_index]
        )
        _mechanic_appearance, _mechanic_surface, novel_raw, novel_processed, novel_cost = (
            BROAD_COLD_START_EVALUATION_FAMILIES[mechanic_index]
        )
        family_id = f"crossed-pair-{signature_index}-{mechanic_index}"
        prefix = f"crossed-{signature_index}-{mechanic_index}"
        scenarios.extend((
            TransitionScenario(
                f"{prefix}-known-H1", -0.10, 0.20, 0.05, False,
                appearance=appearance, surface_hint=surface_hint, family_id=family_id,
            ),
            TransitionScenario(
                f"{prefix}-known-H2", -0.10, -0.20, 0.05, False,
                appearance=appearance, surface_hint=surface_hint, family_id=family_id,
            ),
            TransitionScenario(
                f"{prefix}-novel-H1", novel_raw, novel_processed, novel_cost, True,
                appearance=appearance, surface_hint=surface_hint, family_id=family_id,
            ),
            TransitionScenario(
                f"{prefix}-novel-H2", novel_raw, -novel_processed, novel_cost, True,
                appearance=appearance, surface_hint=surface_hint, family_id=family_id,
            ),
        ))
    return tuple(scenarios)


CROSSED_COLD_START_EVALUATION_SCENARIOS = (
    _build_crossed_cold_start_evaluation_scenarios()
)


STATEFUL_SIGNATURE_SWITCH_MECHANIC_PROFILES = (
    (0.08, 0.12, 0.07),
    (0.12, 0.16, 0.08),
    (0.16, 0.20, 0.06),
    (0.20, 0.22, 0.09),
    (0.24, 0.02, 0.10),
    (-0.24, 0.25, 0.01),
)


def _is_observably_novel_mechanic_profile(
    raw_effect: float,
    processed_effect: float,
    processing_cost: float,
    *,
    tolerance: float = 0.10,
    additional_profiles=(),
) -> bool:
    """Compare visible deltas with training modes and already observed profiles."""
    known_modes = {
        "sample_raw": [item.raw_effect for item in FAMILY_TRAINING_SCENARIOS],
        "process": [-item.processing_cost for item in FAMILY_TRAINING_SCENARIOS],
        "sample_processed": [item.processed_effect for item in FAMILY_TRAINING_SCENARIOS],
    }
    for known_raw, known_processed, known_cost in additional_profiles:
        known_modes["sample_raw"].append(float(known_raw))
        known_modes["process"].append(-float(known_cost))
        known_modes["sample_processed"].extend((
            float(known_processed), -float(known_processed)
        ))
    candidate_modes = {
        "sample_raw": (float(raw_effect),),
        "process": (-float(processing_cost),),
        "sample_processed": (float(processed_effect), -float(processed_effect)),
    }
    return any(
        min(abs(candidate - known) for known in known_modes[action]) > tolerance
        for action, candidates in candidate_modes.items()
        for candidate in candidates
    )


def _build_stateful_signature_switch_scenarios():
    scenarios = []
    phase_by_scenario_id = {}
    for signature_index, (appearance, surface_hint, *_signature_params) in enumerate(
        BROAD_COLD_START_EVALUATION_FAMILIES
    ):
        mechanic_indices = (
            signature_index,
            (signature_index + 1) % len(BROAD_COLD_START_EVALUATION_FAMILIES),
        )
        mechanic_profiles = [
            STATEFUL_SIGNATURE_SWITCH_MECHANIC_PROFILES[index]
            for index in mechanic_indices
        ]

        family_id = f"signature-switch-{signature_index}"
        prefix = f"signature-switch-{signature_index}"

        def add_pair(phase, suffix, raw, processed, cost, expected_novelty):
            for outcome, signed_processed in (
                ("H1", processed),
                ("H2", -processed),
            ):
                scenario_id = f"{prefix}-{suffix}-{outcome}"
                scenarios.append(TransitionScenario(
                    scenario_id, raw, signed_processed, cost, expected_novelty,
                    appearance=appearance, surface_hint=surface_hint,
                    family_id=family_id,
                ))
                phase_by_scenario_id[scenario_id] = phase

        add_pair("known_pre", "known-pre", -0.10, 0.20, 0.05, False)
        add_pair(
            "novel_a", "novel-a", *mechanic_profiles[0],
            _is_observably_novel_mechanic_profile(*mechanic_profiles[0]),
        )
        add_pair(
            "novel_b", "novel-b", *mechanic_profiles[1],
            _is_observably_novel_mechanic_profile(
                *mechanic_profiles[1],
                additional_profiles=(mechanic_profiles[0],),
            ),
        )
        add_pair("known_post", "known-post", -0.10, 0.20, 0.05, False)

    return tuple(scenarios), phase_by_scenario_id


(
    STATEFUL_SIGNATURE_SWITCH_EVALUATION_SCENARIOS,
    STATEFUL_SIGNATURE_SWITCH_PHASE_BY_SCENARIO_ID,
) = _build_stateful_signature_switch_scenarios()


# Matched-signature control: both visible signatures below are present in
# FAMILY_TRAINING_SCENARIOS, so the learner can receive a signature-local prior.
MATCHED_SIGNATURE_NOVEL_MECHANIC_PROFILES = {
    "family-a": ((0.24, 0.12, 0.08), (-0.24, 0.16, 0.10)),
    "family-b": ((-0.24, 0.12, 0.08), (0.24, 0.25, 0.01)),
}


def _build_matched_signature_stateful_scenarios():
    scenarios = []
    phase_by_scenario_id = {}
    training_by_family = {}
    for item in FAMILY_TRAINING_SCENARIOS:
        training_by_family.setdefault(item.family_id, []).append(item)

    for family_id, novel_profiles in MATCHED_SIGNATURE_NOVEL_MECHANIC_PROFILES.items():
        training = training_by_family[family_id]
        first = training[0]
        appearance, surface_hint = first.appearance, first.surface_hint
        family_prefix = f"matched-{family_id}"
        known_raw = first.raw_effect
        known_cost = first.processing_cost
        known_processed = abs(first.processed_effect)

        def add_pair(phase, suffix, raw, processed, cost, expected_novelty):
            for outcome, signed_processed in (("H1", processed), ("H2", -processed)):
                scenario_id = f"{family_prefix}-{suffix}-{outcome}"
                scenarios.append(TransitionScenario(
                    scenario_id, raw, signed_processed, cost, expected_novelty,
                    appearance=appearance, surface_hint=surface_hint,
                    family_id=family_id,
                ))
                phase_by_scenario_id[scenario_id] = phase

        add_pair("known_pre", "known-pre", known_raw, known_processed, known_cost, False)
        first_profile, second_profile = novel_profiles
        add_pair(
            "novel_a", "novel-a", *first_profile,
            _is_observably_novel_mechanic_profile(*first_profile),
        )
        add_pair(
            "novel_b", "novel-b", *second_profile,
            _is_observably_novel_mechanic_profile(
                *second_profile, additional_profiles=(first_profile,)
            ),
        )
        add_pair("known_post", "known-post", known_raw, known_processed, known_cost, False)

    return tuple(scenarios), phase_by_scenario_id


(
    MATCHED_SIGNATURE_STATEFUL_EVALUATION_SCENARIOS,
    MATCHED_SIGNATURE_STATEFUL_PHASE_BY_SCENARIO_ID,
) = _build_matched_signature_stateful_scenarios()


class _ActionLevelFallbackModel(OnlineTransitionModel):
    """Evaluator-only model that backs off to pooled action-token training stats."""

    def __init__(self, base_model: OnlineTransitionModel):
        super().__init__(
            prior_std=base_model.prior_std,
            uncertainty_floor=base_model.uncertainty_floor,
            novelty_sigma_threshold=base_model.novelty_sigma_threshold,
            novelty_absolute_threshold=base_model.novelty_absolute_threshold,
        )
        self._outcomes = deepcopy(base_model._outcomes)
        self._affordance_transitions = deepcopy(base_model._affordance_transitions)
        self.observation_count = base_model.observation_count
        self.novelty_count = base_model.novelty_count

        grouped = {}
        for (token, _signature), stats in self._outcomes.items():
            if stats.count == 0:
                continue
            grouped.setdefault(token, []).append((stats.count, stats.mean, stats.m2))

        self._action_fallback_stats = {}
        for token, buckets in grouped.items():
            count = sum(item[0] for item in buckets)
            pooled_mean = sum(n * value for n, value, _m2 in buckets) / count
            pooled_m2 = sum(
                m2 + n * (value - pooled_mean) ** 2
                for n, value, m2 in buckets
            )
            pooled_std = math.sqrt(max(0.0, pooled_m2 / (count - 1))) if count > 1 else 0.0
            self._action_fallback_stats[token] = (pooled_mean, pooled_std, count)

    def predict(self, observation, action):
        prediction = super().predict(observation, action)
        token = prediction.action_token
        signature = self._visible_signature(observation, action)
        local_stats = self._outcomes[(token, signature)]
        fallback = self._action_fallback_stats.get(token)
        if local_stats.count or fallback is None:
            return prediction

        predicted_delta, pooled_std, _count = fallback
        current_energy = float(observation.agent_state.get("energy", 0.5))
        predicted_energy = min(1.0, max(0.0, current_energy + predicted_delta))
        return replace(
            prediction,
            predicted_energy_delta=predicted_delta,
            energy_uncertainty=max(self.uncertainty_floor, pooled_std),
            predicted_next_energy=predicted_energy,
        )



class _HierarchicalShrinkageModel(_ActionLevelFallbackModel):
    """Evaluator-only blend of local signature evidence and pooled action prior."""

    def __init__(self, base_model: OnlineTransitionModel, *, prior_strength: float = 4.0):
        if (isinstance(prior_strength, bool)
                or not isinstance(prior_strength, (int, float))
                or not math.isfinite(prior_strength) or prior_strength <= 0.0):
            raise ValueError("prior_strength must be positive and finite")
        super().__init__(base_model)
        self.prior_strength = float(prior_strength)

    def predict(self, observation, action):
        prediction = super(_ActionLevelFallbackModel, self).predict(observation, action)
        token = prediction.action_token
        signature = self._visible_signature(observation, action)
        local = self._outcomes[(token, signature)]
        prior = self._action_fallback_stats.get(token)
        if prior is None:
            return prediction

        prior_mean, prior_std, _prior_count = prior
        if local.count == 0:
            local_mean = prior_mean
            local_std = max(self.uncertainty_floor, prior_std)
            local_weight = 0.0
        else:
            local_mean = local.mean
            local_std = max(self.uncertainty_floor, local.sample_std)
            local_weight = local.count / (local.count + self.prior_strength)

        prior_weight = 1.0 - local_weight
        blended_mean = local_weight * local_mean + prior_weight * prior_mean
        blended_variance = (
            local_weight * (local_std ** 2 + (local_mean - blended_mean) ** 2)
            + prior_weight * (prior_std ** 2 + (prior_mean - blended_mean) ** 2)
        )
        uncertainty = max(self.uncertainty_floor, math.sqrt(max(0.0, blended_variance)))
        current_energy = float(observation.agent_state.get("energy", 0.5))
        predicted_energy = min(1.0, max(0.0, current_energy + blended_mean))
        return replace(
            prediction,
            predicted_energy_delta=blended_mean,
            energy_uncertainty=uncertainty,
            predicted_next_energy=predicted_energy,
        )


class _ModeCluster:
    """One bounded transition mode with visible-signature provenance.

    Provenance stores only the serialized observation signature, never hidden family identity.
    """

    def __init__(self, prior_mean: float, prior_std: float, prior_weight: float, *, provenance=()):
        self.prior_mean = float(prior_mean)
        self.prior_std = float(prior_std)
        self.prior_weight = float(prior_weight)
        self.provenance = tuple(sorted(set(provenance)))
        self.local_values = []

    def summary(self, uncertainty_floor: float):
        count = len(self.local_values)
        if count:
            local_mean = mean(self.local_values)
            local_std = (
                math.sqrt(sum((value - local_mean) ** 2 for value in self.local_values) / (count - 1))
                if count > 1 else 0.0
            )
        else:
            local_mean, local_std = self.prior_mean, self.prior_std
        total_weight = self.prior_weight + count
        if total_weight <= 0:
            return self.prior_mean, max(uncertainty_floor, self.prior_std), 0.0
        blended_mean = (self.prior_weight * self.prior_mean + count * local_mean) / total_weight
        variance = (
            self.prior_weight * (self.prior_std ** 2 + (self.prior_mean - blended_mean) ** 2)
            + count * (local_std ** 2 + (local_mean - blended_mean) ** 2)
        ) / total_weight
        return blended_mean, max(uncertainty_floor, math.sqrt(max(0.0, variance))), total_weight

    def update(self, value: float):
        self.local_values.append(float(value))


class _MultiModalHierarchicalModel(_ActionLevelFallbackModel):
    """Evaluator-only mode memory; prediction selection uses pre-observation data only."""

    VALID_PREDICTION_MODES = ("mixture", "nearest_base_prediction")

    def __init__(
        self, base_model: OnlineTransitionModel, prior_clusters_by_action, *,
        max_clusters: int = 4, prediction_mode: str = "mixture",
        provenance_aware: bool = False,
    ):
        super().__init__(base_model)
        if prediction_mode not in self.VALID_PREDICTION_MODES:
            raise ValueError("prediction_mode must be mixture or nearest_base_prediction")
        if not isinstance(provenance_aware, bool):
            raise ValueError("provenance_aware must be a boolean")
        self._prior_mode_clusters_by_action = deepcopy(prior_clusters_by_action)
        self._local_mode_clusters = {}
        self.max_clusters = int(max_clusters)
        self.prediction_mode = prediction_mode
        self.provenance_aware = provenance_aware
        self._last_prediction_diagnostics = {}

    def _matching_signature_prior(self, token: str, signature: str):
        return [
            cluster for cluster in self._prior_mode_clusters_by_action.get(token, [])
            if signature in cluster.provenance
        ]

    def _clusters_for_prediction(self, token: str, signature: str):
        local = self._local_mode_clusters.get((token, signature))
        if local is not None:
            return local
        pooled = self._prior_mode_clusters_by_action.get(token, [])
        if self.provenance_aware:
            matching = self._matching_signature_prior(token, signature)
            if matching:
                return matching
        return pooled

    def _prediction_prior_source(self, token: str, signature: str):
        if (token, signature) in self._local_mode_clusters:
            return "signature_local"
        if self.provenance_aware and self._matching_signature_prior(token, signature):
            return "signature_prior"
        if self._prior_mode_clusters_by_action.get(token):
            return "action_pooled_fallback" if self.provenance_aware else "action_pooled"
        return "no_prior"

    def _cluster_summaries(self, clusters):
        return [cluster.summary(self.uncertainty_floor) for cluster in clusters]

    def predict(self, observation, action):
        # The base prediction is available before the environment is stepped.
        prediction = super().predict(observation, action)
        token = prediction.action_token
        signature = self._visible_signature(observation, action)
        clusters = self._clusters_for_prediction(token, signature)
        summaries = self._cluster_summaries(clusters)
        prior_source = self._prediction_prior_source(token, signature)
        if not summaries:
            self._last_prediction_diagnostics = {
                "prediction_mode": self.prediction_mode,
                "prediction_prior_source": prior_source,
                "prediction_selected_cluster_index": None,
                "prediction_selected_cluster_provenance": (),
            }
            return prediction

        if self.prediction_mode == "nearest_base_prediction":
            # No measured outcome or hidden evaluator label is available here.
            selected_index = min(
                range(len(summaries)),
                key=lambda index: abs(prediction.predicted_energy_delta - summaries[index][0]),
            )
            predicted_delta = summaries[selected_index][0]
            uncertainty = max(self.uncertainty_floor, summaries[selected_index][1])
            selected_provenance = clusters[selected_index].provenance
        else:
            total_weight = sum(item[2] for item in summaries)
            if total_weight <= 0:
                return prediction
            predicted_delta = sum(
                value * weight for value, _std, weight in summaries
            ) / total_weight
            variance = sum(
                weight * (std ** 2 + (value - predicted_delta) ** 2)
                for value, std, weight in summaries
            ) / total_weight
            uncertainty = max(self.uncertainty_floor, math.sqrt(max(0.0, variance)))
            selected_index = None
            selected_provenance = tuple(sorted({
                source for cluster in clusters for source in cluster.provenance
            }))

        self._last_prediction_diagnostics = {
            "prediction_mode": self.prediction_mode,
            "prediction_prior_source": prior_source,
            "prediction_selected_cluster_index": selected_index,
            "prediction_selected_cluster_provenance": selected_provenance,
        }
        current_energy = float(observation.agent_state.get("energy", 0.5))
        predicted_energy = min(1.0, max(0.0, current_energy + predicted_delta))
        return replace(
            prediction, predicted_energy_delta=predicted_delta,
            energy_uncertainty=uncertainty, predicted_next_energy=predicted_energy,
        )

    def update(self, before, action, after, measured_outcome=None):
        token = self._action_token(action)
        signature = self._visible_signature(before, action)
        key = (token, signature)
        prediction_diagnostics = dict(self._last_prediction_diagnostics)
        if not isinstance(measured_outcome, dict):
            measured_outcome = {}
        measured_delta = measured_outcome.get("energy_delta")
        if measured_delta is None:
            measured_delta = (
                float(after.agent_state.get("energy", 0.5))
                - float(before.agent_state.get("energy", 0.5))
            )
        measured_delta = float(measured_delta)

        if key not in self._local_mode_clusters:
            self._local_mode_clusters[key] = deepcopy(
                self._clusters_for_prediction(token, signature)
            )
        clusters = self._local_mode_clusters[key]
        summaries = self._cluster_summaries(clusters)
        if summaries:
            nearest_index = min(
                range(len(summaries)),
                key=lambda index: abs(measured_delta - summaries[index][0]),
            )
            nearest_mean, nearest_std, _weight = summaries[nearest_index]
            mode_distance = abs(measured_delta - nearest_mean)
            mode_threshold = max(
                self.novelty_absolute_threshold,
                self.novelty_sigma_threshold * nearest_std,
            )
            energy_novelty = mode_distance > mode_threshold
        else:
            nearest_index = None
            mode_distance = abs(measured_delta)
            mode_threshold = max(
                self.novelty_absolute_threshold,
                self.novelty_sigma_threshold * self.uncertainty_floor,
            )
            energy_novelty = mode_distance > mode_threshold

        novelty_cluster_provenance = (
            clusters[nearest_index].provenance if nearest_index is not None else ()
        )
        base_update = super().update(before, action, after, measured_outcome)
        if energy_novelty and len(clusters) < self.max_clusters:
            new_cluster = _ModeCluster(
                measured_delta, self.uncertainty_floor, 0.0, provenance=(signature,)
            )
            new_cluster.update(measured_delta)
            clusters.append(new_cluster)
        elif nearest_index is not None:
            clusters[nearest_index].update(measured_delta)
        else:
            new_cluster = _ModeCluster(
                measured_delta, self.uncertainty_floor, 0.0, provenance=(signature,)
            )
            new_cluster.update(measured_delta)
            clusters.append(new_cluster)

        novelty = energy_novelty or base_update["affordance_prediction_error"] is True
        if base_update["novelty_detected"] != novelty:
            self.novelty_count += 1 if novelty else -1
        base_update["novelty_detected"] = novelty
        base_update["mode_distance"] = mode_distance
        base_update["mode_threshold"] = mode_threshold
        base_update["mode_cluster_count"] = len(clusters)
        base_update["normalized_surprise"] = mode_distance / max(mode_threshold, 1e-9)
        base_update.update(prediction_diagnostics)
        base_update["novelty_cluster_index"] = nearest_index
        base_update["novelty_cluster_provenance"] = novelty_cluster_provenance
        return base_update


def _train_multimodal_model(
    noise_std: float,
    seed: int,
    *,
    prior_weight: float = 8.0,
    max_clusters: int = 4,
    prediction_mode: str = "mixture",
    provenance_aware: bool = False,
    scenarios=FAMILY_TRAINING_SCENARIOS,
):
    """Build evaluator-only action priors while retaining signature provenance."""
    base_model = _train_model(noise_std, seed, scenarios=scenarios)
    rng = random.Random(seed)
    clusters_by_key = {}
    assignment_threshold = max(
        base_model.uncertainty_floor * 2.0,
        base_model.novelty_absolute_threshold,
    )
    for scenario in scenarios:
        world = _build_world(scenario)
        for token in ACTION_SEQUENCE:
            before = world.observation()
            action = _action_for(world, token)
            if action is None:
                break
            result = world.step(action)
            measured_delta = float(result.outcome["energy_delta"]) + rng.gauss(0.0, noise_std)
            signature = base_model._visible_signature(before, action)
            clusters = clusters_by_key.setdefault((token, signature), [])
            nearest = min(
                clusters, key=lambda values: abs(measured_delta - mean(values)),
                default=None,
            )
            if nearest is not None and abs(measured_delta - mean(nearest)) <= assignment_threshold:
                nearest.append(measured_delta)
            else:
                clusters.append([measured_delta])

    prior_clusters_by_action = {}
    for (token, signature), clusters in clusters_by_key.items():
        for values in clusters:
            cluster_mean = mean(values)
            cluster_std = (
                math.sqrt(sum((value - cluster_mean) ** 2 for value in values) / (len(values) - 1))
                if len(values) > 1 else base_model.uncertainty_floor
            )
            prior_clusters_by_action.setdefault(token, []).append(
                _ModeCluster(
                    cluster_mean, cluster_std, prior_weight, provenance=(signature,)
                )
            )
    return _MultiModalHierarchicalModel(
        base_model, prior_clusters_by_action, max_clusters=max_clusters,
        prediction_mode=prediction_mode, provenance_aware=provenance_aware,
    )


def evaluate_hierarchical_shrinkage_sweep(
    *,
    noise_levels=(0.005, 0.02, 0.04),
    sigma_thresholds=(0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5),
    prior_strengths=(1.0, 2.0, 4.0, 8.0),
    training_noise_std: float = 0.005,
    seeds=(11, 23, 37, 53, 71, 89, 101, 131, 151, 181),
    evaluation_scenarios=COLD_START_EVALUATION_SCENARIOS,
    episodes_per_replication: int = 1,
    persist_state_within_family: bool = False,
    scenario_phase_by_id=None,
    include_multimodal_method: bool = False,
    include_multimodal_ablation_methods: bool = False,
) -> dict:
    """Evaluate independent replications, optionally preserving state across a scenario family."""
    levels = tuple(float(v) for v in noise_levels)
    thresholds = tuple(float(v) for v in sigma_thresholds)
    strengths = tuple(float(v) for v in prior_strengths)
    seed_list = tuple(seeds)
    if (isinstance(episodes_per_replication, bool)
            or not isinstance(episodes_per_replication, int)
            or episodes_per_replication < 1):
        raise ValueError("episodes_per_replication must be a positive integer")
    if not isinstance(persist_state_within_family, bool):
        raise ValueError("persist_state_within_family must be a boolean")
    if not isinstance(include_multimodal_method, bool):
        raise ValueError("include_multimodal_method must be a boolean")
    if not isinstance(include_multimodal_ablation_methods, bool):
        raise ValueError("include_multimodal_ablation_methods must be a boolean")
    if include_multimodal_ablation_methods and not include_multimodal_method:
        raise ValueError("multimodal ablations require include_multimodal_method=True")
    if scenario_phase_by_id is None:
        phase_by_id = {}
    elif isinstance(scenario_phase_by_id, dict):
        phase_by_id = dict(scenario_phase_by_id)
    else:
        raise ValueError("scenario_phase_by_id must be a dictionary")
    if (not levels or any(not math.isfinite(v) or v < 0 for v in levels)
            or len(set(levels)) != len(levels)):
        raise ValueError("noise_levels must be unique, finite and non-negative")
    if (not thresholds or any(not math.isfinite(v) or v <= 0 for v in thresholds)
            or len(set(thresholds)) != len(thresholds)):
        raise ValueError("sigma_thresholds must be unique, positive and finite")
    if (not strengths or any(not math.isfinite(v) or v <= 0 for v in strengths)
            or len(set(strengths)) != len(strengths)):
        raise ValueError("prior_strengths must be unique, positive and finite")
    if (isinstance(training_noise_std, bool)
            or not isinstance(training_noise_std, (int, float))
            or not math.isfinite(training_noise_std) or training_noise_std < 0):
        raise ValueError("training_noise_std must be finite and non-negative")
    if (not seed_list or any(isinstance(v, bool) or not isinstance(v, int) for v in seed_list)
            or len(set(seed_list)) != len(seed_list)):
        raise ValueError("seeds must be unique integers")
    if len(seed_list) < 2:
        raise ValueError("at least two seeds are required to measure repeated-episode adaptation")
    scenarios = tuple(evaluation_scenarios)
    if (not scenarios or any(not isinstance(item, TransitionScenario) for item in scenarios)
            or len({item.scenario_id for item in scenarios}) != len(scenarios)):
        raise ValueError("evaluation_scenarios must contain unique TransitionScenario values")
    if not {(item.appearance, item.surface_hint) for item in scenarios}:
        raise ValueError("evaluation_scenarios must include at least one visible signature")
    if not any(not item.expected_novelty for item in scenarios) or not any(item.expected_novelty for item in scenarios):
        raise ValueError("evaluation_scenarios must include known and novel outcomes")
    scenario_ids = {item.scenario_id for item in scenarios}
    if phase_by_id and (
        set(phase_by_id) != scenario_ids
        or any(not isinstance(value, str) or not value.strip() for value in phase_by_id.values())
    ):
        raise ValueError("scenario_phase_by_id must map every scenario id to a non-empty phase")
    if persist_state_within_family:
        if any(not isinstance(item.family_id, str) or not item.family_id for item in scenarios):
            raise ValueError("stateful family evaluation requires a family_id for every scenario")
        grouped_scenarios = {}
        for item in scenarios:
            grouped_scenarios.setdefault(item.family_id, []).append(item)
        if any(len({
            (item.appearance, item.surface_hint) for item in group
        }) != 1 for group in grouped_scenarios.values()):
            raise ValueError("each stateful family must contain exactly one visible signature")
        scenario_groups = tuple(grouped_scenarios.items())
    else:
        scenario_groups = tuple((item.scenario_id, (item,)) for item in scenarios)

    base = _train_model(float(training_noise_std), seed=2991, scenarios=FAMILY_TRAINING_SCENARIOS)
    methods = [("online_transition", base), ("action_fallback_transition", _ActionLevelFallbackModel(base))]
    if include_multimodal_method:
        multimodal_template = _train_multimodal_model(
            float(training_noise_std), seed=2991, prior_weight=8.0,
            max_clusters=4, scenarios=FAMILY_TRAINING_SCENARIOS,
        )
        methods.append(("multimodal_transition", multimodal_template))
        if include_multimodal_ablation_methods:
            nearest_prediction = deepcopy(multimodal_template)
            nearest_prediction.prediction_mode = "nearest_base_prediction"
            methods.append(("multimodal_nearest_prediction", nearest_prediction))
            provenance_aware = deepcopy(multimodal_template)
            provenance_aware.provenance_aware = True
            methods.append(("multimodal_provenance_transition", provenance_aware))
    for strength in strengths:
        methods.append((f"hierarchical_shrinkage_{strength:g}", _HierarchicalShrinkageModel(base, prior_strength=strength)))

    results = {}
    for level in levels:
        by_threshold = {}
        for threshold in thresholds:
            by_method = {}
            for method, trained in methods:
                template = deepcopy(trained)
                template.novelty_sigma_threshold = threshold
                trial_method = (
                    method if method in (
                        "online_transition", "action_fallback_transition",
                        "multimodal_transition", "multimodal_nearest_prediction",
                        "multimodal_provenance_transition",
                    ) else "hierarchical_shrinkage_transition"
                )
                trials = []
                for _group_id, group_scenarios in scenario_groups:
                    # Each replication starts from a fresh model. In stateful-family
                    # mode, only scenarios within the same visible family share updates.
                    for replication_seed in seed_list:
                        group_model = deepcopy(template)
                        for scenario in group_scenarios:
                            for episode_index in range(episodes_per_replication):
                                episode_seed = replication_seed + episode_index * 1000003
                                trial = _run_trial(
                                    trial_method,
                                    scenario,
                                    seed=episode_seed,
                                    trained_online=group_model,
                                    noise_std=level,
                                    copy_trained_online=False,
                                )
                                trial["adaptation_episode_index"] = episode_index
                                trial["replication_seed"] = replication_seed
                                if phase_by_id:
                                    trial["scenario_phase"] = phase_by_id[scenario.scenario_id]
                                trials.append(trial)

                known = [trial for trial in trials if not trial["expected_novelty"]]
                novel = [trial for trial in trials if trial["expected_novelty"]]
                first_trials = [trial for trial in trials if trial["adaptation_episode_index"] == 0]
                repeated_trials = [trial for trial in trials if trial["adaptation_episode_index"] > 0]
                first_known = [trial for trial in first_trials if not trial["expected_novelty"]]
                first_novel = [trial for trial in first_trials if trial["expected_novelty"]]
                repeated_known = [trial for trial in repeated_trials if not trial["expected_novelty"]]
                repeated_novel = [trial for trial in repeated_trials if trial["expected_novelty"]]
                interval_count = sum(trial["interval_count"] for trial in trials)
                interval_hits = sum(trial["interval_hit_count"] for trial in trials)

                def subset_metrics(subset, known_subset, novel_subset):
                    fp_count = sum(bool(x["novelty_detected"]) for x in known_subset)
                    novel_count = sum(bool(x["novelty_detected"]) for x in novel_subset)
                    subset_interval_count = sum(x["interval_count"] for x in subset)
                    return {
                        "trial_count": len(subset),
                        "known_trial_count": len(known_subset),
                        "novel_trial_count": len(novel_subset),
                        "false_positive_rate": fp_count / len(known_subset) if known_subset else None,
                        "false_positive_rate_wilson_95": _wilson_interval(fp_count, len(known_subset)) if known_subset else None,
                        "novelty_detection_rate": novel_count / len(novel_subset) if novel_subset else None,
                        "novelty_detection_rate_wilson_95": _wilson_interval(novel_count, len(novel_subset)) if novel_subset else None,
                        "mean_absolute_prediction_error": (
                            sum(x["absolute_error_sum"] for x in subset) / subset_interval_count
                            if subset_interval_count else None
                        ),
                        "mean_interactions": mean(x["interactions"] for x in subset) if subset else None,
                    }

                def detailed_group_metrics(group_trials):
                    group_known = [x for x in group_trials if not x["expected_novelty"]]
                    group_novel = [x for x in group_trials if x["expected_novelty"]]
                    group_intervals = sum(x["interval_count"] for x in group_trials)
                    group_hits = sum(x["interval_hit_count"] for x in group_trials)
                    group_error = sum(x["absolute_error_sum"] for x in group_trials)
                    mode_count = sum(x.get("mode_diagnostic_count", 0) for x in group_trials)
                    mode_distance = sum(x.get("mode_distance_sum", 0.0) for x in group_trials)
                    def merge_counts(field):
                        merged = {}
                        for trial in group_trials:
                            for key, value in trial.get(field, {}).items():
                                merged[key] = merged.get(key, 0) + value
                        return merged
                    return {
                        "trial_count": len(group_trials),
                        "known_trial_count": len(group_known),
                        "novel_trial_count": len(group_novel),
                        "novelty_recall": mean(float(x["novelty_detected"]) for x in group_novel) if group_novel else None,
                        "novelty_recall_wilson_95": _wilson_interval(sum(bool(x["novelty_detected"]) for x in group_novel), len(group_novel)) if group_novel else None,
                        "false_positive_rate": mean(float(x["novelty_detected"]) for x in group_known) if group_known else None,
                        "false_positive_rate_wilson_95": _wilson_interval(sum(bool(x["novelty_detected"]) for x in group_known), len(group_known)) if group_known else None,
                        **(_summarize_false_positive_trials(group_known) if group_known else {
                            "false_positive_count": 0,
                            "false_positive_early_stop_count": 0,
                            "false_positive_early_stop_rate": 0.0,
                            "mean_false_positive_detection_step": None,
                            "false_positive_detection_step_counts": {},
                        }),
                        "mean_interactions": mean(x["interactions"] for x in group_trials) if group_trials else None,
                        "prediction_interval_coverage": group_hits / group_intervals if group_intervals else None,
                        "mean_absolute_prediction_error": group_error / group_intervals if group_intervals else None,
                        "mean_mode_distance": mode_distance / mode_count if mode_count else None,
                        "mode_diagnostic_count": mode_count,
                        "prediction_prior_source_counts": merge_counts("prediction_prior_source_counts"),
                        "prediction_cluster_provenance_counts": merge_counts("prediction_cluster_provenance_counts"),
                        "prediction_selected_cluster_counts": merge_counts("prediction_selected_cluster_counts"),
                    }

                visible_signatures = sorted({
                    (item.appearance, item.surface_hint) for item in scenarios
                })
                scenarios_by_id = {item.scenario_id: item for item in scenarios}
                per_visible_signature = {}
                for appearance, surface_hint in visible_signatures:
                    signature_trials = [
                        x for x in trials
                        if (scenarios_by_id[x["scenario_id"]].appearance,
                            scenarios_by_id[x["scenario_id"]].surface_hint)
                        == (appearance, surface_hint)
                    ]
                    signature_first = [x for x in signature_trials if x["adaptation_episode_index"] == 0]
                    signature_repeated = [x for x in signature_trials if x["adaptation_episode_index"] > 0]
                    per_visible_signature[f"{appearance}/{surface_hint}"] = {
                        **detailed_group_metrics(signature_trials),
                        "first_encounter_metrics": detailed_group_metrics(signature_first),
                        "post_adaptation_metrics": detailed_group_metrics(signature_repeated),
                    }

                family_ids = sorted({
                    item.family_id for item in scenarios if item.family_id is not None
                })
                per_scenario_family = {}
                for family_id in family_ids:
                    family_trials = [
                        x for x in trials
                        if scenarios_by_id[x["scenario_id"]].family_id == family_id
                    ]
                    family_first = [
                        x for x in family_trials if x["adaptation_episode_index"] == 0
                    ]
                    family_repeated = [
                        x for x in family_trials if x["adaptation_episode_index"] > 0
                    ]
                    per_scenario_family[family_id] = {
                        **detailed_group_metrics(family_trials),
                        "first_episode_metrics": detailed_group_metrics(family_first),
                        "later_episode_metrics": detailed_group_metrics(family_repeated),
                        "first_encounter_metrics": detailed_group_metrics(family_first),
                        "post_adaptation_metrics": detailed_group_metrics(family_repeated),
                    }

                per_signature_mechanic_pair = (
                    {} if persist_state_within_family else per_scenario_family
                )
                per_novel_mechanic_profile = {}
                if not persist_state_within_family:
                    profile_family_ids = {}
                    for item in scenarios:
                        if item.expected_novelty and item.family_id is not None:
                            profile = (
                                item.raw_effect,
                                abs(item.processed_effect),
                                item.processing_cost,
                            )
                            profile_family_ids.setdefault(profile, set()).add(item.family_id)

                    for profile, grouped_family_ids in sorted(profile_family_ids.items()):
                        profile_trials = [
                            x for x in trials
                            if scenarios_by_id[x["scenario_id"]].family_id in grouped_family_ids
                        ]
                        profile_first = [
                            x for x in profile_trials if x["adaptation_episode_index"] == 0
                        ]
                        profile_repeated = [
                            x for x in profile_trials if x["adaptation_episode_index"] > 0
                        ]
                        profile_key = (
                            f"raw={profile[0]:.3f}|processed={profile[1]:.3f}"
                            f"|cost={profile[2]:.3f}"
                        )
                        per_novel_mechanic_profile[profile_key] = {
                            **detailed_group_metrics(profile_trials),
                            "signature_count": len({
                                (scenarios_by_id[x["scenario_id"]].appearance,
                                 scenarios_by_id[x["scenario_id"]].surface_hint)
                                for x in profile_trials
                            }),
                            "first_encounter_metrics": detailed_group_metrics(profile_first),
                            "post_adaptation_metrics": detailed_group_metrics(profile_repeated),
                        }

                scenario_phase_metrics = {}
                scenario_phase_episode_metrics = {}
                for phase in sorted(set(phase_by_id.values())):
                    phase_trials = [x for x in trials if x.get("scenario_phase") == phase]
                    scenario_phase_metrics[phase] = detailed_group_metrics(phase_trials)
                    scenario_phase_episode_metrics[phase] = [
                        {
                            "adaptation_episode_index": episode_index,
                            **detailed_group_metrics([
                                x for x in phase_trials
                                if x["adaptation_episode_index"] == episode_index
                            ]),
                        }
                        for episode_index in range(episodes_per_replication)
                    ]

                per_replication_metrics = []
                for replication_seed in seed_list:
                    replication_trials = [
                        x for x in trials if x["replication_seed"] == replication_seed
                    ]
                    per_replication_metrics.append({
                        "replication_seed": replication_seed,
                        **detailed_group_metrics(replication_trials),
                    })

                per_adaptation_episode_metrics = []
                for episode_index in range(episodes_per_replication):
                    episode_trials = [
                        x for x in trials if x["adaptation_episode_index"] == episode_index
                    ]
                    per_adaptation_episode_metrics.append({
                        "adaptation_episode_index": episode_index,
                        **detailed_group_metrics(episode_trials),
                    })

                by_method[method] = {
                    "scenario_count": len(scenarios),
                    "known_scenario_count": sum(not item.expected_novelty for item in scenarios),
                    "novel_scenario_count": sum(item.expected_novelty for item in scenarios),
                    "trial_count": len(trials),
                    "known_trial_count": len(known),
                    "novel_trial_count": len(novel),
                    "novelty_recall": mean(float(x["novelty_detected"]) for x in novel) if novel else None,
                    "novelty_recall_wilson_95": _wilson_interval(sum(bool(x["novelty_detected"]) for x in novel), len(novel)) if novel else None,
                    "false_positive_rate": mean(float(x["novelty_detected"]) for x in known) if known else None,
                    "false_positive_rate_wilson_95": _wilson_interval(sum(bool(x["novelty_detected"]) for x in known), len(known)) if known else None,
                    **_summarize_false_positive_trials(known),
                    "mean_false_stop_interaction_cost": mean(x["false_stop_interaction_cost"] for x in known) if known else None,
                    "mean_interactions": mean(x["interactions"] for x in trials),
                    "prediction_interval_coverage": interval_hits / interval_count if interval_count else None,
                    "mean_absolute_prediction_error": sum(x["absolute_error_sum"] for x in trials) / interval_count if interval_count else None,
                    "mean_mode_distance": (
                        sum(x.get("mode_distance_sum", 0.0) for x in trials)
                        / sum(x.get("mode_diagnostic_count", 0) for x in trials)
                        if sum(x.get("mode_diagnostic_count", 0) for x in trials) else None
                    ),
                    "mode_diagnostic_count": sum(x.get("mode_diagnostic_count", 0) for x in trials),
                    "prediction_prior_source_counts": {
                        key: sum(x.get("prediction_prior_source_counts", {}).get(key, 0) for x in trials)
                        for key in sorted({
                            key for x in trials for key in x.get("prediction_prior_source_counts", {})
                        })
                    },
                    "prediction_cluster_provenance_counts": {
                        key: sum(x.get("prediction_cluster_provenance_counts", {}).get(key, 0) for x in trials)
                        for key in sorted({
                            key for x in trials for key in x.get("prediction_cluster_provenance_counts", {})
                        })
                    },
                    "prediction_selected_cluster_counts": {
                        key: sum(x.get("prediction_selected_cluster_counts", {}).get(key, 0) for x in trials)
                        for key in sorted({
                            key for x in trials for key in x.get("prediction_selected_cluster_counts", {})
                        })
                    },
                    "episodes_per_scenario": len(seed_list) * episodes_per_replication,
                    "episodes_per_replication": episodes_per_replication,
                    "replication_count": len(seed_list),
                    "model_state_persisted_within_scenario": True,
                    "model_state_persisted_across_scenarios_within_family": persist_state_within_family,
                    "model_state_reset_between_scenarios": not persist_state_within_family,
                    "model_state_reset_between_families": True,
                    "model_state_reset_between_replications": True,
                    "first_encounter_scope": (
                        "per-scenario after prior family scenarios may have updated state"
                        if persist_state_within_family
                        else "per-scenario with fresh model state"
                    ),
                    "first_encounter_metrics": subset_metrics(first_trials, first_known, first_novel),
                    "post_adaptation_metrics": subset_metrics(repeated_trials, repeated_known, repeated_novel),
                    "per_visible_signature": per_visible_signature,
                    "per_scenario_family": per_scenario_family,
                    "per_signature_mechanic_pair": per_signature_mechanic_pair,
                    "per_novel_mechanic_profile": per_novel_mechanic_profile,
                    "per_scenario_phase_metrics": scenario_phase_metrics,
                    "per_scenario_phase_episode_metrics": scenario_phase_episode_metrics,
                    "per_replication_metrics": per_replication_metrics,
                    "per_adaptation_episode_metrics": per_adaptation_episode_metrics,
                }
            by_threshold[str(threshold)] = by_method
        results[str(level)] = by_threshold

    return {
        "training_noise_std": float(training_noise_std),
        "seed_count": len(seed_list),
        "replication_count": len(seed_list),
        "episodes_per_replication": episodes_per_replication,
        "persist_state_within_family": persist_state_within_family,
        "multimodal_method_included": include_multimodal_method,
        "multimodal_ablation_methods_included": include_multimodal_ablation_methods,
        "scenario_phase_count": len(set(phase_by_id.values())),
        "first_encounter_scope": (
            "per-scenario after prior family scenarios may have updated state"
            if persist_state_within_family
            else "per-scenario with fresh model state"
        ),
        "scenario_count": len(scenarios),
        "known_scenario_count": sum(not item.expected_novelty for item in scenarios),
        "novel_scenario_count": sum(item.expected_novelty for item in scenarios),
        "first_encounter_known_scenario_count": sum(not item.expected_novelty for item in scenarios),
        "first_encounter_novel_scenario_count": sum(item.expected_novelty for item in scenarios),
        "prior_strengths": list(strengths),
        "episodes_per_scenario": len(seed_list) * episodes_per_replication,
        "results": results,
        "hidden_family_labels_used_by_learner": False,
        "expected_novelty_labels_used_by_learner": False,
        "production_predictor_modified": False,
    }


def evaluate_action_fallback_sweep(
    *,
    noise_levels=(0.005, 0.02, 0.04),
    sigma_thresholds=(0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5),
    training_noise_std: float = 0.005,
    seeds=(11, 23, 37, 53, 71, 89, 101, 131, 151, 181),
) -> dict:
    """Compare signature-local cold start with evaluator-only pooled action priors."""
    raw_levels = tuple(noise_levels)
    if (not raw_levels or any(
            isinstance(level, bool) or not isinstance(level, (int, float))
            or not math.isfinite(level) or level < 0.0
            for level in raw_levels)):
        raise ValueError("noise_levels must be non-empty, finite and non-negative")
    levels = tuple(float(level) for level in raw_levels)
    raw_thresholds = tuple(sigma_thresholds)
    if (not raw_thresholds or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0.0
            for value in raw_thresholds)):
        raise ValueError("sigma_thresholds must be non-empty, positive and finite")
    thresholds = tuple(float(value) for value in raw_thresholds)
    seed_list = tuple(seeds)
    if len(set(levels)) != len(levels) or len(set(thresholds)) != len(thresholds):
        raise ValueError("noise levels and sigma thresholds must be unique")
    if (isinstance(training_noise_std, bool)
            or not isinstance(training_noise_std, (int, float))
            or not math.isfinite(training_noise_std)
            or training_noise_std < 0.0):
        raise ValueError("training_noise_std must be finite and non-negative")
    if not seed_list or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seed_list):
        raise ValueError("at least one integer evaluation seed is required")
    if len(set(seed_list)) != len(seed_list):
        raise ValueError("evaluation seeds must be unique")

    base_model = _train_model(
        float(training_noise_std), seed=2991, scenarios=FAMILY_TRAINING_SCENARIOS
    )
    fallback_model = _ActionLevelFallbackModel(base_model)
    results = {}
    methods = (
        ("online_transition", base_model),
        ("action_fallback_transition", fallback_model),
    )
    for level in levels:
        by_threshold = {}
        for threshold in thresholds:
            by_method = {}
            for method, trained_model in methods:
                model = deepcopy(trained_model)
                model.novelty_sigma_threshold = threshold
                trials = [
                    _run_trial(
                        method, scenario, seed=seed, trained_online=model,
                        noise_std=level,
                    )
                    for scenario in COLD_START_EVALUATION_SCENARIOS
                    for seed in seed_list
                ]
                novel = [trial for trial in trials if trial["expected_novelty"]]
                known = [trial for trial in trials if not trial["expected_novelty"]]
                interval_count = sum(trial["interval_count"] for trial in trials)
                interval_hits = sum(trial["interval_hit_count"] for trial in trials)
                by_method[method] = {
                    "trial_count": len(trials),
                    "known_trial_count": len(known),
                    "novel_trial_count": len(novel),
                    "novelty_recall": (
                        mean(float(trial["novelty_detected"]) for trial in novel)
                        if novel else None
                    ),
                    "novelty_recall_wilson_95": (
                        _wilson_interval(
                            sum(bool(trial["novelty_detected"]) for trial in novel), len(novel)
                        ) if novel else None
                    ),
                    "false_positive_rate": (
                        mean(float(trial["novelty_detected"]) for trial in known)
                        if known else None
                    ),
                    "false_positive_rate_wilson_95": (
                        _wilson_interval(
                            sum(bool(trial["novelty_detected"]) for trial in known), len(known)
                        ) if known else None
                    ),
                    **_summarize_false_positive_trials(known),
                    "mean_false_stop_interaction_cost": (
                        mean(trial["false_stop_interaction_cost"] for trial in known)
                        if known else None
                    ),
                    "mean_interactions": mean(trial["interactions"] for trial in trials),
                    "prediction_interval_coverage": (
                        interval_hits / interval_count if interval_count else None
                    ),
                    "mean_95_interval_width": (
                        sum(trial["interval_width_sum"] for trial in trials) / interval_count
                        if interval_count else None
                    ),
                    "mean_absolute_prediction_error": (
                        sum(trial["absolute_error_sum"] for trial in trials) / interval_count
                        if interval_count else None
                    ),
                }
            by_threshold[str(threshold)] = by_method
        results[str(level)] = by_threshold

    return {
        "training_noise_std": float(training_noise_std),
        "training_scenario_ids": [s.scenario_id for s in FAMILY_TRAINING_SCENARIOS],
        "evaluation_scenario_ids": [s.scenario_id for s in COLD_START_EVALUATION_SCENARIOS],
        "seed_count": len(seed_list),
        "interaction_budget": len(ACTION_SEQUENCE),
        "action_fallback_tokens": sorted(fallback_model._action_fallback_stats),
        "results": results,
        "hidden_family_labels_used_by_learner": False,
        "expected_novelty_labels_used_by_learner": False,
        "production_predictor_modified": False,
    }


def evaluate_cold_start_novelty_sweep(
    *,
    noise_levels=(0.005, 0.02, 0.04),
    sigma_thresholds=(1.25, 1.4, 1.45, 1.5, 1.6, 2.0, 3.0),
    training_noise_std: float = 0.005,
    seeds=(11, 23, 37, 53, 71),
) -> dict:
    """Sweep cold-start novelty sensitivity on an unseen signature with known controls."""
    raw_levels = tuple(noise_levels)
    if (not raw_levels or any(
            isinstance(level, bool) or not isinstance(level, (int, float))
            or not math.isfinite(level) or level < 0.0
            for level in raw_levels)):
        raise ValueError("noise_levels must be non-empty, finite and non-negative")
    levels = tuple(float(level) for level in raw_levels)
    raw_thresholds = tuple(sigma_thresholds)
    if (not raw_thresholds or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value <= 0.0
            for value in raw_thresholds)):
        raise ValueError("sigma_thresholds must be non-empty, positive and finite")
    thresholds = tuple(float(value) for value in raw_thresholds)
    seed_list = tuple(seeds)
    if len(set(levels)) != len(levels):
        raise ValueError("noise_levels must be unique")
    if (isinstance(training_noise_std, bool)
            or not isinstance(training_noise_std, (int, float))
            or not math.isfinite(training_noise_std)
            or training_noise_std < 0.0):
        raise ValueError("training_noise_std must be finite and non-negative")
    if not thresholds or any(not math.isfinite(value) or value <= 0.0 for value in thresholds):
        raise ValueError("sigma_thresholds must be non-empty, positive and finite")
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("sigma_thresholds must be unique")
    if not seed_list or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seed_list):
        raise ValueError("at least one integer evaluation seed is required")

    base_online = _train_model(
        float(training_noise_std), seed=2991, scenarios=FAMILY_TRAINING_SCENARIOS
    )
    base_decomposed, calibrated_uncertainty = _train_decomposed_online_model(
        float(training_noise_std), seed=2992, scenarios=FAMILY_TRAINING_SCENARIOS
    )
    results = {}
    for level in levels:
        by_threshold = {}
        for threshold in thresholds:
            by_method = {}
            for method, base_model in (
                ("online_transition", base_online),
                ("decomposed_online_transition", base_decomposed),
            ):
                model = deepcopy(base_model)
                model.novelty_sigma_threshold = threshold
                trials = [
                    _run_trial(
                        method,
                        scenario,
                        seed=seed,
                        trained_online=model,
                        noise_std=level,
                        calibrated_uncertainty_by_action=calibrated_uncertainty,
                    )
                    for scenario in COLD_START_EVALUATION_SCENARIOS
                    for seed in seed_list
                ]
                novel = [trial for trial in trials if trial["expected_novelty"]]
                known = [trial for trial in trials if not trial["expected_novelty"]]
                interval_count = sum(trial["interval_count"] for trial in trials)
                interval_hits = sum(trial["interval_hit_count"] for trial in trials)
                by_method[method] = {
                    "trial_count": len(trials),
                    "known_trial_count": len(known),
                    "novel_trial_count": len(novel),
                    "novelty_recall": (
                        mean(float(trial["novelty_detected"]) for trial in novel)
                        if novel else None
                    ),
                    "novelty_recall_wilson_95": (
                        _wilson_interval(
                            sum(bool(trial["novelty_detected"]) for trial in novel), len(novel)
                        ) if novel else None
                    ),
                    "false_positive_rate": (
                        mean(float(trial["novelty_detected"]) for trial in known)
                        if known else None
                    ),
                    "false_positive_rate_wilson_95": (
                        _wilson_interval(
                            sum(bool(trial["novelty_detected"]) for trial in known), len(known)
                        ) if known else None
                    ),
                    **_summarize_false_positive_trials(known),
                    "mean_false_stop_interaction_cost": (
                        mean(trial["false_stop_interaction_cost"] for trial in known)
                        if known else None
                    ),
                    "total_false_stop_interaction_cost": sum(
                        trial["false_stop_interaction_cost"] for trial in known
                    ),
                    "prediction_interval_coverage": (
                        interval_hits / interval_count if interval_count else None
                    ),
                    "mean_95_interval_width": (
                        sum(trial["interval_width_sum"] for trial in trials) / interval_count
                        if interval_count else None
                    ),
                    "mean_absolute_prediction_error": (
                        sum(trial["absolute_error_sum"] for trial in trials) / interval_count
                        if interval_count else None
                    ),
                    "mean_interactions": mean(trial["interactions"] for trial in trials),
                }
            by_threshold[str(threshold)] = by_method
        results[str(level)] = by_threshold

    return {
        "training_noise_std": float(training_noise_std),
        "training_scenario_ids": [s.scenario_id for s in FAMILY_TRAINING_SCENARIOS],
        "evaluation_scenario_ids": [s.scenario_id for s in COLD_START_EVALUATION_SCENARIOS],
        "seed_count": len(seed_list),
        "interaction_budget": len(ACTION_SEQUENCE),
        "predictive_prior_std": base_online.prior_std,
        "results": results,
        "hidden_family_labels_used_by_learner": False,
        "expected_novelty_labels_used_by_learner": False,
        "production_predictor_modified": False,
    }
