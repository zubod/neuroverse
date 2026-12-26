"""Independent-family and held-out-combination checks for Stage C."""
import json
import random
from copy import deepcopy
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from v3_stage_c_comparison import (
    evaluate_action_fallback_sweep,
    evaluate_hierarchical_shrinkage_sweep,
    evaluate_cold_start_novelty_sweep,
    evaluate_family_generalization,
    _run_trial,
    _summarize_false_positive_trials,
    COLD_START_EVALUATION_SCENARIOS,
    EXPANDED_COLD_START_EVALUATION_SCENARIOS,
    BROAD_COLD_START_EVALUATION_SCENARIOS,
    BROAD_COLD_START_EVALUATION_FAMILIES,
    CROSSED_COLD_START_SIGNATURE_MECHANIC_PAIRS,
    CROSSED_COLD_START_EVALUATION_SCENARIOS,
    _is_observably_novel_mechanic_profile,
    STATEFUL_SIGNATURE_SWITCH_EVALUATION_SCENARIOS,
    STATEFUL_SIGNATURE_SWITCH_PHASE_BY_SCENARIO_ID,
    MATCHED_SIGNATURE_STATEFUL_EVALUATION_SCENARIOS,
    MATCHED_SIGNATURE_STATEFUL_PHASE_BY_SCENARIO_ID,
    _wilson_interval,
    _ActionLevelFallbackModel,
    _HierarchicalShrinkageModel,
    _train_model,
    _train_multimodal_model,
    _MultiModalHierarchicalModel,
    ACTION_SEQUENCE,
    FAMILY_TRAINING_SCENARIOS,
)
from v3_stage_c_transition_model import OnlineTransitionModel
from v3_stage_c_eval import _action_for, _build_world


class StageCFamilyGeneralizationTests(unittest.TestCase):
    def test_family_split_and_equal_interaction_budget(self):
        report = evaluate_family_generalization(
            noise_levels=(0.005, 0.02, 0.04),
            training_noise_std=0.005,
            seeds=(11, 23, 37),
        )
        self.assertEqual(report["training_family_count"], 2)
        self.assertEqual(report["evaluation_family_count"], 3)
        print("STAGE_C_FAMILY_GENERALIZATION=" + json.dumps(report["results"], sort_keys=True))
        self.assertEqual(len(report["training_scenario_ids"]), 4)
        self.assertEqual(len(report["evaluation_scenario_ids"]), 8)
        self.assertFalse(report["heldout_combinations_used_for_training"])
        self.assertFalse(report["hidden_family_labels_used_by_learner"])
        self.assertFalse(report["production_predictor_modified"])
        for level in ("0.005", "0.02", "0.04"):
            for method in ("online_transition", "decomposed_online_transition"):
                metrics = report["results"][level][method]
                self.assertEqual(metrics["trial_count"], 24)
                self.assertLessEqual(metrics["mean_interactions"], 3)
                self.assertGreaterEqual(metrics["mean_false_stop_interaction_cost"], 0.0)
                self.assertEqual(set(metrics["families"]), {"family-a", "family-b", "family-c"})
                expected_family_trials = {"family-a": 9, "family-b": 9, "family-c": 6}
                for family_id, family in metrics["families"].items():
                    self.assertEqual(family["trial_count"], expected_family_trials[family_id])
                    self.assertLessEqual(family["mean_interactions"], 3)

    def test_report_does_not_expose_hidden_transition_values(self):
        report = evaluate_family_generalization(
            noise_levels=(0.005,),
            training_noise_std=0.005,
            seeds=(101, 202),
        )
        payload = json.dumps(report, sort_keys=True)
        for hidden_key in ("raw_effect", "processed_effect", "processing_cost",
                           "filterable-resource", "true_type"):
            self.assertNotIn(hidden_key, payload)

    def test_invalid_noise_and_seed_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_family_generalization(noise_levels=())
        with self.assertRaises(ValueError):
            evaluate_family_generalization(noise_levels=(0.02, 0.02))
        with self.assertRaises(ValueError):
            evaluate_family_generalization(training_noise_std=-0.01)
        with self.assertRaises(ValueError):
            evaluate_family_generalization(seeds=(True,))


    def test_learner_update_boundary_excludes_evaluator_and_hidden_metadata(self):
        original_update = OnlineTransitionModel.update
        captured = []

        def spy_update(model, before, action, after, measured_outcome=None):
            captured.append(repr((before, action, after, measured_outcome)))
            return original_update(model, before, action, after, measured_outcome)

        with patch.object(OnlineTransitionModel, "update", new=spy_update):
            evaluate_family_generalization(
                noise_levels=(0.005,),
                training_noise_std=0.005,
                seeds=(11,),
            )

        self.assertTrue(captured)
        forbidden = (
            "family_id", "expected_novelty", "raw_effect", "processed_effect",
            "processing_cost", "filterable-resource", "true_type",
        )
        for learner_input in captured:
            for field in forbidden:
                self.assertNotIn(field, learner_input)

    def test_cold_start_threshold_sweep_measures_known_controls_and_novel_cases(self):
        report = evaluate_cold_start_novelty_sweep(
            noise_levels=(0.005, 0.02, 0.04),
            sigma_thresholds=(1.25, 1.4, 1.45, 1.5, 1.6, 2.0, 3.0),
            training_noise_std=0.005,
            seeds=(11, 23, 37, 53, 71, 89, 101, 131, 151, 181),
        )
        print("STAGE_C_COLD_START_SWEEP=" + json.dumps(report["results"], sort_keys=True))
        self.assertEqual(report["predictive_prior_std"], 0.15)
        self.assertEqual(len(report["evaluation_scenario_ids"]), 4)
        self.assertFalse(report["hidden_family_labels_used_by_learner"])
        self.assertFalse(report["expected_novelty_labels_used_by_learner"])
        for level in ("0.005", "0.02", "0.04"):
            for threshold in ("1.25", "1.4", "1.45", "1.5", "1.6", "2.0", "3.0"):
                for method in ("online_transition", "decomposed_online_transition"):
                    metrics = report["results"][level][threshold][method]
                    self.assertEqual(metrics["trial_count"], 40)
                    self.assertEqual(metrics["known_trial_count"], 20)
                    self.assertEqual(metrics["novel_trial_count"], 20)
                    self.assertEqual(set(metrics["novelty_recall_wilson_95"]), {"lower", "upper"})
                    self.assertEqual(set(metrics["false_positive_rate_wilson_95"]), {"lower", "upper"})
                    self.assertLessEqual(metrics["novelty_recall_wilson_95"]["lower"], metrics["novelty_recall"])
                    self.assertGreaterEqual(metrics["novelty_recall_wilson_95"]["upper"], metrics["novelty_recall"])
                    self.assertLessEqual(metrics["false_positive_rate_wilson_95"]["lower"], metrics["false_positive_rate"])
                    self.assertGreaterEqual(metrics["false_positive_rate_wilson_95"]["upper"], metrics["false_positive_rate"])
                    self.assertGreaterEqual(metrics["novelty_recall"], 0.0)
                    self.assertLessEqual(metrics["novelty_recall"], 1.0)
                    self.assertGreaterEqual(metrics["false_positive_rate"], 0.0)
                    self.assertLessEqual(metrics["false_positive_rate"], 1.0)
                    self.assertLessEqual(metrics["mean_interactions"], 3)
                    self.assertGreaterEqual(metrics["mean_false_stop_interaction_cost"], 0.0)
                    self.assertEqual(
                        metrics["false_positive_count"],
                        round(metrics["false_positive_rate"] * metrics["known_trial_count"]),
                    )
                    self.assertEqual(
                        sum(metrics["false_positive_detection_step_counts"].values()),
                        metrics["false_positive_count"],
                    )
                    self.assertLessEqual(
                        metrics["false_positive_early_stop_count"],
                        metrics["false_positive_count"],
                    )
        for method in ("online_transition", "decomposed_online_transition"):
            sensitive = report["results"]["0.005"]["1.45"][method]
            lower_threshold = report["results"]["0.005"]["1.4"][method]
            baseline = report["results"]["0.005"]["3.0"][method]
            self.assertAlmostEqual(sensitive["novelty_recall"], 1.0)
            self.assertAlmostEqual(sensitive["false_positive_rate"], 0.0)
            self.assertEqual(sensitive["false_positive_count"], 0)
            self.assertEqual(sensitive["known_trial_count"], 20)
            self.assertEqual(sensitive["novel_trial_count"], 20)
            self.assertAlmostEqual(lower_threshold["novelty_recall"], 1.0)
            self.assertAlmostEqual(lower_threshold["false_positive_rate"], 0.1)
            self.assertEqual(lower_threshold["false_positive_count"], 2)
            self.assertEqual(lower_threshold["false_positive_detection_step_counts"], {"3": 2})
            self.assertEqual(lower_threshold["false_positive_early_stop_count"], 0)
            self.assertAlmostEqual(baseline["novelty_recall"], 0.0)
            self.assertAlmostEqual(baseline["false_positive_rate"], 0.0)

    def test_false_alarm_count_is_separate_from_early_stop_opportunity_cost(self):
        class FakeWorld:
            def __init__(self):
                self.step_count = 0

            def observation(self):
                return {"step": self.step_count}

            def step(self, action):
                self.step_count += 1
                return SimpleNamespace(
                    observation={"step": self.step_count},
                    outcome={"energy_delta": 0.0},
                )

        class FakePredictor:
            def __init__(self, detection_step):
                self.detection_step = detection_step

            def predict(self, before, action):
                return SimpleNamespace(
                    predicted_energy_delta=0.0,
                    energy_uncertainty=0.1,
                )

            def update(self, before, action, after, measured):
                return {
                    "affordance_prediction_error": None,
                    "novelty_detected": after["step"] >= self.detection_step,
                }

        known = COLD_START_EVALUATION_SCENARIOS[0]
        with patch("v3_stage_c_comparison._build_world", side_effect=lambda scenario: FakeWorld()):
            with patch("v3_stage_c_comparison._action_for", side_effect=lambda world, token: token):
                final_alarm = _run_trial(
                    "online_transition", known, seed=7,
                    trained_online=FakePredictor(3), noise_std=0.0,
                )
                early_alarm = _run_trial(
                    "online_transition", known, seed=7,
                    trained_online=FakePredictor(1), noise_std=0.0,
                )

        self.assertTrue(final_alarm["novelty_detected"])
        self.assertEqual(final_alarm["novelty_detection_step"], 3)
        self.assertFalse(final_alarm["stopped_after_novelty"])
        self.assertEqual(final_alarm["false_stop_interaction_cost"], 0)
        self.assertTrue(early_alarm["novelty_detected"])
        self.assertEqual(early_alarm["novelty_detection_step"], 1)
        self.assertTrue(early_alarm["stopped_after_novelty"])
        self.assertEqual(early_alarm["false_stop_interaction_cost"], 2)

        summary = _summarize_false_positive_trials([final_alarm, early_alarm])
        self.assertEqual(summary["false_positive_count"], 2)
        self.assertEqual(summary["false_positive_early_stop_count"], 1)
        self.assertAlmostEqual(summary["false_positive_early_stop_rate"], 0.5)
        self.assertAlmostEqual(summary["mean_false_positive_detection_step"], 2.0)
        self.assertEqual(summary["false_positive_detection_step_counts"], {"1": 1, "3": 1})

    def test_action_level_fallback_uses_only_pooled_public_action_statistics(self):
        base = _train_model(0.005, seed=2991, scenarios=FAMILY_TRAINING_SCENARIOS)
        fallback = _ActionLevelFallbackModel(base)
        self.assertEqual(
            set(fallback._action_fallback_stats),
            {"sample_raw", "process", "sample_processed"},
        )
        scenario = COLD_START_EVALUATION_SCENARIOS[0]
        world = _build_world(scenario)
        before = world.observation()
        action = _action_for(world, "sample_raw")
        local_prediction = base.predict(before, action)
        fallback_prediction = fallback.predict(before, action)
        expected_mean = fallback._action_fallback_stats["sample_raw"][0]
        self.assertEqual(local_prediction.predicted_energy_delta, 0.0)
        self.assertAlmostEqual(fallback_prediction.predicted_energy_delta, expected_mean)
        self.assertNotEqual(fallback_prediction.predicted_energy_delta, local_prediction.predicted_energy_delta)
        self.assertFalse(any("family" in key for key in fallback._action_fallback_stats))

    def test_action_fallback_sweep_reports_paired_cold_start_metrics(self):
        report = evaluate_action_fallback_sweep(
            noise_levels=(0.005, 0.02, 0.04),
            sigma_thresholds=(0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5),
            training_noise_std=0.005,
            seeds=(11, 23, 37, 53, 71, 89, 101, 131, 151, 181),
        )
        print("STAGE_C_ACTION_FALLBACK_SWEEP=" + json.dumps(report["results"], sort_keys=True))
        self.assertEqual(report["seed_count"], 10)
        self.assertEqual(report["action_fallback_tokens"], ["process", "sample_processed", "sample_raw"])
        self.assertFalse(report["hidden_family_labels_used_by_learner"])
        self.assertFalse(report["expected_novelty_labels_used_by_learner"])
        self.assertFalse(report["production_predictor_modified"])
        for level in ("0.005", "0.02", "0.04"):
            for threshold in ("0.9", "1.0", "1.1", "1.2", "1.3", "1.4", "1.5"):
                for method in ("online_transition", "action_fallback_transition"):
                    metrics = report["results"][level][threshold][method]
                    self.assertEqual(metrics["trial_count"], 40)
                    self.assertEqual(metrics["known_trial_count"], 20)
                    self.assertEqual(metrics["novel_trial_count"], 20)
                    self.assertLessEqual(metrics["novelty_recall_wilson_95"]["lower"], metrics["novelty_recall"])
                    self.assertGreaterEqual(metrics["novelty_recall_wilson_95"]["upper"], metrics["novelty_recall"])
                    self.assertLessEqual(metrics["false_positive_rate_wilson_95"]["lower"], metrics["false_positive_rate"])
                    self.assertGreaterEqual(metrics["false_positive_rate_wilson_95"]["upper"], metrics["false_positive_rate"])
                    self.assertLessEqual(metrics["mean_interactions"], 3)
                    self.assertEqual(
                        sum(metrics["false_positive_detection_step_counts"].values()),
                        metrics["false_positive_count"],
                    )

    def test_wilson_interval_handles_boundaries_and_rejects_invalid_counts(self):
        zero = _wilson_interval(0, 20)
        full = _wilson_interval(20, 20)
        middle = _wilson_interval(10, 20)
        self.assertEqual(zero["lower"], 0.0)
        self.assertGreater(zero["upper"], 0.0)
        self.assertLess(full["lower"], 1.0)
        self.assertEqual(full["upper"], 1.0)
        self.assertLess(middle["lower"], 0.5)
        self.assertGreater(middle["upper"], 0.5)
        for successes, trials in ((0, 0), (-1, 4), (5, 4), (True, 4), (1, True)):
            with self.assertRaises(ValueError):
                _wilson_interval(successes, trials)
        with self.assertRaises(ValueError):
            _wilson_interval(1, 4, z=0.0)

    def test_hierarchical_shrinkage_transitions_smoothly_from_prior_to_local(self):
        base = _train_model(0.005, seed=2991, scenarios=FAMILY_TRAINING_SCENARIOS)
        model = _HierarchicalShrinkageModel(base, prior_strength=4.0)
        scenario = COLD_START_EVALUATION_SCENARIOS[0]
        world = _build_world(scenario)
        observation = world.observation()
        action = _action_for(world, "sample_raw")
        token = model._action_token(action)
        signature = model._visible_signature(observation, action)
        prior_mean = model._action_fallback_stats[token][0]
        prior_prediction = model.predict(observation, action)
        self.assertAlmostEqual(prior_prediction.predicted_energy_delta, prior_mean)
        model._outcomes[(token, signature)].update(0.30)
        one_observation = model.predict(observation, action)
        expected_one = 0.2 * 0.30 + 0.8 * prior_mean
        self.assertAlmostEqual(one_observation.predicted_energy_delta, expected_one)
        model._outcomes[(token, signature)].update(0.30)
        model._outcomes[(token, signature)].update(0.30)
        model._outcomes[(token, signature)].update(0.30)
        four_observations = model.predict(observation, action)
        expected_four = 0.5 * 0.30 + 0.5 * prior_mean
        self.assertAlmostEqual(four_observations.predicted_energy_delta, expected_four)
        self.assertGreater(four_observations.predicted_energy_delta, one_observation.predicted_energy_delta)
        self.assertFalse(any("family" in str(key) for key in model._action_fallback_stats))

    def test_hierarchical_shrinkage_sweep_reports_controlled_metrics(self):
        report = evaluate_hierarchical_shrinkage_sweep(
            noise_levels=(0.005, 0.02, 0.04),
            sigma_thresholds=(1.0, 1.2, 1.4),
            prior_strengths=(1.0, 4.0, 8.0),
            training_noise_std=0.005,
            seeds=(11, 23, 37, 53, 71, 89, 101, 131, 151, 181),
        )
        print("STAGE_C_HIERARCHICAL_SHRINKAGE_SWEEP=" + json.dumps(report["results"], sort_keys=True))
        self.assertEqual(report["seed_count"], 10)
        self.assertEqual(report["prior_strengths"], [1.0, 4.0, 8.0])
        self.assertFalse(report["hidden_family_labels_used_by_learner"])
        self.assertFalse(report["expected_novelty_labels_used_by_learner"])
        self.assertFalse(report["production_predictor_modified"])
        for level in ("0.005", "0.02", "0.04"):
            for threshold in ("1.0", "1.2", "1.4"):
                for method in (
                    "online_transition",
                    "action_fallback_transition",
                    "hierarchical_shrinkage_1",
                    "hierarchical_shrinkage_4",
                    "hierarchical_shrinkage_8",
                ):
                    metrics = report["results"][level][threshold][method]
                    self.assertEqual(metrics["trial_count"], 40)
                    self.assertEqual(metrics["known_trial_count"], 20)
                    self.assertEqual(metrics["novel_trial_count"], 20)
                    self.assertLessEqual(metrics["novelty_recall_wilson_95"]["lower"], metrics["novelty_recall"])
                    self.assertGreaterEqual(metrics["novelty_recall_wilson_95"]["upper"], metrics["novelty_recall"])
                    self.assertLessEqual(metrics["false_positive_rate_wilson_95"]["lower"], metrics["false_positive_rate"])
                    self.assertGreaterEqual(metrics["false_positive_rate_wilson_95"]["upper"], metrics["false_positive_rate"])
                    self.assertLessEqual(metrics["mean_interactions"], 3)

    def test_hierarchical_sweep_persists_state_across_episodes_but_reports_first_exposure(self):
        report = evaluate_hierarchical_shrinkage_sweep(
            noise_levels=(0.005,),
            sigma_thresholds=(1.0,),
            prior_strengths=(1.0, 8.0),
            training_noise_std=0.005,
            seeds=(11, 23, 37),
            episodes_per_replication=3,
        )
        self.assertEqual(report["episodes_per_scenario"], 9)
        self.assertEqual(report["replication_count"], 3)
        self.assertEqual(report["episodes_per_replication"], 3)
        for method in ("hierarchical_shrinkage_1", "hierarchical_shrinkage_8"):
            metrics = report["results"]["0.005"]["1.0"][method]
            self.assertTrue(metrics["model_state_persisted_within_scenario"])
            self.assertTrue(metrics["model_state_reset_between_scenarios"])
            self.assertEqual(metrics["episodes_per_scenario"], 9)
            self.assertTrue(metrics["model_state_reset_between_replications"])
            first = metrics["first_encounter_metrics"]
            self.assertEqual(first["trial_count"], 12)
            self.assertEqual(first["known_trial_count"], 6)
            self.assertEqual(first["novel_trial_count"], 6)
            repeated = metrics["post_adaptation_metrics"]
            self.assertEqual(repeated["trial_count"], 24)
            self.assertEqual(repeated["known_trial_count"], 12)
            self.assertEqual(repeated["novel_trial_count"], 12)
            self.assertEqual(len(metrics["per_replication_metrics"]), 3)
            self.assertEqual(len(metrics["per_adaptation_episode_metrics"]), 3)
            for replication in metrics["per_replication_metrics"]:
                self.assertEqual(replication["trial_count"], 12)
                self.assertEqual(replication["known_trial_count"], 6)
                self.assertEqual(replication["novel_trial_count"], 6)
            for episode in metrics["per_adaptation_episode_metrics"]:
                self.assertEqual(episode["trial_count"], 12)
                self.assertEqual(episode["known_trial_count"], 6)
                self.assertEqual(episode["novel_trial_count"], 6)

        with self.assertRaises(ValueError):
            evaluate_hierarchical_shrinkage_sweep(
                noise_levels=(0.005,), sigma_thresholds=(1.0,),
                prior_strengths=(1.0,), seeds=(11,),
            )

    def test_expanded_scenarios_increase_first_encounter_sample_without_cross_family_leakage(self):
        report = evaluate_hierarchical_shrinkage_sweep(
            noise_levels=(0.005,),
            sigma_thresholds=(1.0,),
            prior_strengths=(1.0, 4.0),
            training_noise_std=0.005,
            seeds=(11, 23, 37),
            evaluation_scenarios=EXPANDED_COLD_START_EVALUATION_SCENARIOS,
            episodes_per_replication=3,
        )
        self.assertEqual(report["scenario_count"], 12)
        self.assertEqual(report["first_encounter_known_scenario_count"], 6)
        self.assertEqual(report["first_encounter_novel_scenario_count"], 6)
        for method in ("hierarchical_shrinkage_1", "hierarchical_shrinkage_4"):
            metrics = report["results"]["0.005"]["1.0"][method]
            self.assertEqual(metrics["scenario_count"], 12)
            self.assertEqual(metrics["trial_count"], 108)
            self.assertEqual(metrics["first_encounter_metrics"]["trial_count"], 36)
            self.assertEqual(metrics["first_encounter_metrics"]["known_trial_count"], 18)
            self.assertEqual(metrics["first_encounter_metrics"]["novel_trial_count"], 18)
            self.assertEqual(metrics["post_adaptation_metrics"]["trial_count"], 72)
            self.assertEqual(metrics["post_adaptation_metrics"]["known_trial_count"], 36)
            self.assertEqual(metrics["post_adaptation_metrics"]["novel_trial_count"], 36)
            self.assertTrue(metrics["model_state_reset_between_scenarios"])
            self.assertTrue(metrics["model_state_reset_between_replications"])

    def test_expanded_hierarchical_sweep_reports_full_noise_threshold_strength_grid(self):
        report = evaluate_hierarchical_shrinkage_sweep(
            noise_levels=(0.005, 0.02, 0.04),
            sigma_thresholds=(1.0, 1.2, 1.4),
            prior_strengths=(1.0, 4.0, 8.0),
            training_noise_std=0.005,
            seeds=(11, 23, 37, 53, 71),
            evaluation_scenarios=EXPANDED_COLD_START_EVALUATION_SCENARIOS,
            episodes_per_replication=2,
        )
        print("STAGE_C_EXPANDED_HIERARCHICAL_SHRINKAGE_SWEEP=" + json.dumps(report, sort_keys=True))
        self.assertEqual(report["scenario_count"], 12)
        self.assertEqual(report["first_encounter_known_scenario_count"], 6)
        self.assertEqual(report["first_encounter_novel_scenario_count"], 6)
        self.assertEqual(report["seed_count"], 5)
        self.assertEqual(report["episodes_per_replication"], 2)
        self.assertEqual(report["prior_strengths"], [1.0, 4.0, 8.0])
        self.assertFalse(report["hidden_family_labels_used_by_learner"])
        self.assertFalse(report["expected_novelty_labels_used_by_learner"])
        self.assertFalse(report["production_predictor_modified"])
        for level in ("0.005", "0.02", "0.04"):
            for threshold in ("1.0", "1.2", "1.4"):
                for method in (
                    "online_transition",
                    "action_fallback_transition",
                    "hierarchical_shrinkage_1",
                    "hierarchical_shrinkage_4",
                    "hierarchical_shrinkage_8",
                ):
                    metrics = report["results"][level][threshold][method]
                    self.assertEqual(metrics["scenario_count"], 12)
                    self.assertEqual(metrics["trial_count"], 120)
                    self.assertEqual(metrics["known_trial_count"], 60)
                    self.assertEqual(metrics["novel_trial_count"], 60)
                    self.assertEqual(metrics["first_encounter_metrics"]["trial_count"], 60)
                    self.assertEqual(metrics["first_encounter_metrics"]["known_trial_count"], 30)
                    self.assertEqual(metrics["first_encounter_metrics"]["novel_trial_count"], 30)
                    self.assertEqual(metrics["post_adaptation_metrics"]["trial_count"], 60)
                    self.assertEqual(metrics["post_adaptation_metrics"]["known_trial_count"], 30)
                    self.assertEqual(metrics["post_adaptation_metrics"]["novel_trial_count"], 30)
                    self.assertTrue(metrics["model_state_persisted_within_scenario"])
                    self.assertTrue(metrics["model_state_reset_between_scenarios"])
                    self.assertTrue(metrics["model_state_reset_between_replications"])
                    self.assertLessEqual(metrics["mean_interactions"], 3)

    def test_broad_cold_start_families_have_distinct_hidden_novel_mechanics(self):
        self.assertEqual(len(BROAD_COLD_START_EVALUATION_FAMILIES), 6)
        novel_parameter_tuples = {
            (raw, processed, cost)
            for _appearance, _surface, raw, processed, cost
            in BROAD_COLD_START_EVALUATION_FAMILIES
        }
        self.assertEqual(len(novel_parameter_tuples), 6)
        for family_index, (appearance, surface, raw, processed, cost) in enumerate(
            BROAD_COLD_START_EVALUATION_FAMILIES
        ):
            family_scenarios = [
                scenario for scenario in BROAD_COLD_START_EVALUATION_SCENARIOS
                if scenario.family_id == f"broad-family-{family_index}"
            ]
            self.assertEqual(len(family_scenarios), 4)
            self.assertTrue(all(
                (scenario.appearance, scenario.surface_hint) == (appearance, surface)
                for scenario in family_scenarios
            ))
            known = [scenario for scenario in family_scenarios if not scenario.expected_novelty]
            novel = [scenario for scenario in family_scenarios if scenario.expected_novelty]
            self.assertEqual(
                {(scenario.raw_effect, scenario.processed_effect, scenario.processing_cost)
                 for scenario in known},
                {(-0.10, 0.20, 0.05), (-0.10, -0.20, 0.05)},
            )
            self.assertEqual(
                {(scenario.raw_effect, abs(scenario.processed_effect), scenario.processing_cost)
                 for scenario in novel},
                {(raw, processed, cost)},
            )

    def test_multimodal_prediction_ablation_uses_pre_observation_prediction_and_tracks_provenance(self):
        base = _train_model(
            0.005, seed=2991, scenarios=FAMILY_TRAINING_SCENARIOS
        )
        nearest = _train_multimodal_model(
            0.005, seed=2991, prediction_mode="nearest_base_prediction",
            scenarios=FAMILY_TRAINING_SCENARIOS,
        )
        provenance = _train_multimodal_model(
            0.005, seed=2991, provenance_aware=True,
            scenarios=FAMILY_TRAINING_SCENARIOS,
        )
        scenario = STATEFUL_SIGNATURE_SWITCH_EVALUATION_SCENARIOS[0]
        world = _build_world(scenario)
        observation = world.observation()
        token = ACTION_SEQUENCE[0]
        action = _action_for(world, token)
        signature = base._visible_signature(observation, action)

        base_prediction = _ActionLevelFallbackModel(base).predict(observation, action)
        clusters = nearest._clusters_for_prediction(token, signature)
        summaries = nearest._cluster_summaries(clusters)
        expected_index = min(
            range(len(summaries)),
            key=lambda index: abs(
                base_prediction.predicted_energy_delta - summaries[index][0]
            ),
        )
        prediction = nearest.predict(observation, action)
        self.assertAlmostEqual(
            prediction.predicted_energy_delta, summaries[expected_index][0]
        )
        self.assertEqual(
            nearest._last_prediction_diagnostics["prediction_selected_cluster_index"],
            expected_index,
        )
        self.assertEqual(
            nearest._last_prediction_diagnostics["prediction_mode"],
            "nearest_base_prediction",
        )

        all_prior_clusters = [
            cluster
            for action_clusters in nearest._prior_mode_clusters_by_action.values()
            for cluster in action_clusters
        ]
        self.assertTrue(all(cluster.provenance for cluster in all_prior_clusters))
        self.assertTrue(all(
            isinstance(source, str)
            and set(json.loads(source)) == {"type_token", "visible_attributes"}
            for cluster in all_prior_clusters for source in cluster.provenance
        ))

        provenance_prediction = provenance.predict(observation, action)
        self.assertTrue(math.isfinite(provenance_prediction.predicted_energy_delta))
        self.assertIn(
            provenance._last_prediction_diagnostics["prediction_prior_source"],
            {"signature_prior", "action_pooled_fallback"},
        )
        self.assertTrue(provenance.provenance_aware)

    def test_stateful_signature_switch_tracks_second_mechanic_and_known_return(self):
        scenarios = STATEFUL_SIGNATURE_SWITCH_EVALUATION_SCENARIOS
        phase_by_id = STATEFUL_SIGNATURE_SWITCH_PHASE_BY_SCENARIO_ID
        self.assertEqual(len(scenarios), 48)
        self.assertEqual(len(phase_by_id), 48)
        self.assertEqual(set(phase_by_id.values()), {
            "known_pre", "novel_a", "novel_b", "known_post",
        })

        families = {}
        hidden_profile_signatures = {}
        for scenario in scenarios:
            families.setdefault(scenario.family_id, []).append(scenario)
        self.assertEqual(len(families), 6)
        for family_id, family_scenarios in families.items():
            self.assertEqual(len(family_scenarios), 8, family_id)
            signature = (family_scenarios[0].appearance, family_scenarios[0].surface_hint)
            self.assertEqual(len({
                (item.appearance, item.surface_hint) for item in family_scenarios
            }), 1)
            phases = {}
            for item in family_scenarios:
                phase = phase_by_id[item.scenario_id]
                phases.setdefault(phase, []).append(item)
                if phase in ("novel_a", "novel_b"):
                    profile = (
                        item.raw_effect, abs(item.processed_effect), item.processing_cost
                    )
                    hidden_profile_signatures.setdefault(profile, set()).add(signature)
            self.assertEqual(set(phases), {
                "known_pre", "novel_a", "novel_b", "known_post",
            })
            for phase in ("known_pre", "known_post"):
                self.assertEqual(len(phases[phase]), 2)
                self.assertEqual({item.expected_novelty for item in phases[phase]}, {False})
                self.assertEqual(
                    {(item.raw_effect, item.processed_effect, item.processing_cost)
                     for item in phases[phase]},
                    {(-0.10, 0.20, 0.05), (-0.10, -0.20, 0.05)},
                )
            self.assertEqual(len(phases["novel_a"]), 2)
            profile_a_values = {
                (item.raw_effect, abs(item.processed_effect), item.processing_cost)
                for item in phases["novel_a"]
            }
            self.assertEqual(len(profile_a_values), 1)
            profile_a = next(iter(profile_a_values))
            observable_novelty_a = _is_observably_novel_mechanic_profile(*profile_a)
            self.assertEqual(
                {item.expected_novelty for item in phases["novel_a"]},
                {observable_novelty_a},
            )

            self.assertEqual(len(phases["novel_b"]), 2)
            profile_b_values = {
                (item.raw_effect, abs(item.processed_effect), item.processing_cost)
                for item in phases["novel_b"]
            }
            self.assertEqual(len(profile_b_values), 1)
            profile_b = next(iter(profile_b_values))
            observable_novelty_b = _is_observably_novel_mechanic_profile(
                *profile_b, additional_profiles=(profile_a,)
            )
            self.assertEqual(
                {item.expected_novelty for item in phases["novel_b"]},
                {observable_novelty_b},
            )

        self.assertEqual(len(hidden_profile_signatures), 6)
        self.assertTrue(all(len(signatures) == 2 for signatures in hidden_profile_signatures.values()))
        self.assertEqual(
            sum(item.expected_novelty for item in scenarios), 8,
            "Only two of six hidden-new profiles are outside known observable transition support",
        )

        expected_family_counts = {
            family_id: (
                sum(not item.expected_novelty for item in family_scenarios),
                sum(item.expected_novelty for item in family_scenarios),
            )
            for family_id, family_scenarios in families.items()
        }

        report = evaluate_hierarchical_shrinkage_sweep(
            noise_levels=(0.005, 0.04),
            sigma_thresholds=(1.0, 1.4),
            prior_strengths=(1.0, 4.0, 8.0),
            training_noise_std=0.005,
            seeds=(11, 23, 37, 53, 71),
            evaluation_scenarios=scenarios,
            episodes_per_replication=8,
            persist_state_within_family=True,
            scenario_phase_by_id=phase_by_id,
            include_multimodal_method=True,
            include_multimodal_ablation_methods=True,
        )
        print("STAGE_C_STATEFUL_SIGNATURE_SWITCH_SWEEP=" + json.dumps(report, sort_keys=True))
        self.assertEqual(report["scenario_count"], 48)
        self.assertEqual(report["known_scenario_count"], 40)
        self.assertEqual(report["novel_scenario_count"], 8)
        self.assertEqual(report["first_encounter_known_scenario_count"], 40)
        self.assertEqual(report["first_encounter_novel_scenario_count"], 8)
        self.assertEqual(report["replication_count"], 5)
        self.assertEqual(report["episodes_per_replication"], 8)
        self.assertEqual(report["episodes_per_scenario"], 40)
        self.assertTrue(report["persist_state_within_family"])
        self.assertTrue(report["multimodal_method_included"])
        self.assertTrue(report["multimodal_ablation_methods_included"])
        self.assertEqual(report["scenario_phase_count"], 4)
        self.assertEqual(
            report["first_encounter_scope"],
            "per-scenario after prior family scenarios may have updated state",
        )

        phase_scenario_counts = {
            "known_pre": (12, 0),
            "novel_a": (8, 4),
            "novel_b": (8, 4),
            "known_post": (12, 0),
        }
        for noise in ("0.005", "0.04"):
            for threshold in ("1.0", "1.4"):
                for method in (
                    "online_transition",
                    "action_fallback_transition",
                    "hierarchical_shrinkage_1",
                    "hierarchical_shrinkage_4",
                    "hierarchical_shrinkage_8",
                    "multimodal_transition",
                    "multimodal_nearest_prediction",
                    "multimodal_provenance_transition",
                ):
                    metrics = report["results"][noise][threshold][method]
                    self.assertEqual(metrics["trial_count"], 1920)
                    self.assertEqual(metrics["known_trial_count"], 1600)
                    self.assertEqual(metrics["novel_trial_count"], 320)
                    self.assertEqual(metrics["first_encounter_metrics"]["trial_count"], 240)
                    self.assertEqual(metrics["first_encounter_metrics"]["known_trial_count"], 200)
                    self.assertEqual(metrics["first_encounter_metrics"]["novel_trial_count"], 40)
                    self.assertEqual(metrics["post_adaptation_metrics"]["trial_count"], 1680)
                    self.assertEqual(metrics["post_adaptation_metrics"]["known_trial_count"], 1400)
                    self.assertEqual(metrics["post_adaptation_metrics"]["novel_trial_count"], 280)
                    self.assertEqual(len(metrics["per_scenario_family"]), 6)
                    self.assertEqual(metrics["per_signature_mechanic_pair"], {})
                    self.assertEqual(metrics["per_novel_mechanic_profile"], {})
                    self.assertTrue(metrics["model_state_persisted_across_scenarios_within_family"])
                    self.assertFalse(metrics["model_state_reset_between_scenarios"])
                    self.assertTrue(metrics["model_state_reset_between_families"])
                    self.assertTrue(metrics["model_state_reset_between_replications"])
                    for family_id, family_metrics in metrics["per_scenario_family"].items():
                        known_scenarios, novel_scenarios = expected_family_counts[family_id]
                        self.assertEqual(family_metrics["trial_count"], 320)
                        self.assertEqual(family_metrics["known_trial_count"], known_scenarios * 40)
                        self.assertEqual(family_metrics["novel_trial_count"], novel_scenarios * 40)
                    self.assertEqual(set(metrics["per_scenario_phase_metrics"]), {
                        "known_pre", "novel_a", "novel_b", "known_post",
                    })
                    for phase, phase_metrics in metrics["per_scenario_phase_metrics"].items():
                        known_scenarios, novel_scenarios = phase_scenario_counts[phase]
                        self.assertEqual(phase_metrics["trial_count"], 480)
                        self.assertEqual(phase_metrics["known_trial_count"], known_scenarios * 40)
                        self.assertEqual(phase_metrics["novel_trial_count"], novel_scenarios * 40)
                        episode_metrics = metrics["per_scenario_phase_episode_metrics"][phase]
                        self.assertEqual(len(episode_metrics), 8)
                        for episode in episode_metrics:
                            self.assertEqual(episode["trial_count"], 60)
                            self.assertEqual(episode["known_trial_count"], known_scenarios * 5)
                            self.assertEqual(episode["novel_trial_count"], novel_scenarios * 5)
                    for replication in metrics["per_replication_metrics"]:
                        self.assertEqual(replication["trial_count"], 384)
                        self.assertEqual(replication["known_trial_count"], 320)
                        self.assertEqual(replication["novel_trial_count"], 64)
                    for episode in metrics["per_adaptation_episode_metrics"]:
                        self.assertEqual(episode["trial_count"], 240)
                        self.assertEqual(episode["known_trial_count"], 200)
                        self.assertEqual(episode["novel_trial_count"], 40)
                    self.assertLessEqual(metrics["mean_interactions"], 3)
                    if method in {
                        "multimodal_transition", "multimodal_nearest_prediction",
                        "multimodal_provenance_transition",
                    }:
                        self.assertGreater(metrics["mode_diagnostic_count"], 0)
                        self.assertIsNotNone(metrics["mean_mode_distance"])
                        self.assertTrue(metrics["prediction_prior_source_counts"])
                        self.assertTrue(metrics["prediction_cluster_provenance_counts"])
        
        self.assertFalse(report["hidden_family_labels_used_by_learner"])
        self.assertFalse(report["expected_novelty_labels_used_by_learner"])
        self.assertFalse(report["production_predictor_modified"])

    def test_matched_training_signatures_exercise_signature_conditioned_priors(self):
        scenarios = MATCHED_SIGNATURE_STATEFUL_EVALUATION_SCENARIOS
        phase_by_id = MATCHED_SIGNATURE_STATEFUL_PHASE_BY_SCENARIO_ID
        self.assertEqual(len(scenarios), 16)
        self.assertEqual(sum(not item.expected_novelty for item in scenarios), 8)
        self.assertEqual(sum(item.expected_novelty for item in scenarios), 8)
        self.assertEqual(set(item.family_id for item in scenarios), {"family-a", "family-b"})

        training_by_family = {}
        for item in FAMILY_TRAINING_SCENARIOS:
            training_by_family.setdefault(item.family_id, []).append(item)
        for family_id, family_scenarios in (
            (family, [item for item in scenarios if item.family_id == family])
            for family in ("family-a", "family-b")
        ):
            training = training_by_family[family_id]
            visible = {(item.appearance, item.surface_hint) for item in training}
            evaluated = {(item.appearance, item.surface_hint) for item in family_scenarios}
            self.assertEqual(evaluated, visible)
            known = [item for item in family_scenarios if not item.expected_novelty]
            self.assertEqual(
                {(item.raw_effect, abs(item.processed_effect), item.processing_cost) for item in known},
                {(item.raw_effect, abs(item.processed_effect), item.processing_cost) for item in training},
            )

        report = evaluate_hierarchical_shrinkage_sweep(
            noise_levels=(0.005, 0.04),
            sigma_thresholds=(1.0, 1.4),
            prior_strengths=(1.0, 4.0, 8.0),
            training_noise_std=0.005,
            seeds=(11, 23, 37, 53, 71),
            evaluation_scenarios=scenarios,
            episodes_per_replication=8,
            persist_state_within_family=True,
            scenario_phase_by_id=phase_by_id,
            include_multimodal_method=True,
            include_multimodal_ablation_methods=True,
        )
        print("STAGE_C_MATCHED_SIGNATURE_STATEFUL_SWEEP=" + json.dumps(report, sort_keys=True))
        self.assertEqual(report["scenario_count"], 16)
        self.assertEqual(report["known_scenario_count"], 8)
        self.assertEqual(report["novel_scenario_count"], 8)
        self.assertEqual(report["replication_count"], 5)
        self.assertEqual(report["episodes_per_replication"], 8)
        self.assertTrue(report["persist_state_within_family"])
        self.assertEqual(report["scenario_phase_count"], 4)
        self.assertFalse(report["hidden_family_labels_used_by_learner"])
        self.assertFalse(report["expected_novelty_labels_used_by_learner"])
        self.assertFalse(report["production_predictor_modified"])

        for noise in ("0.005", "0.04"):
            for threshold in ("1.0", "1.4"):
                for method in (
                    "online_transition", "action_fallback_transition",
                    "hierarchical_shrinkage_1", "hierarchical_shrinkage_4",
                    "hierarchical_shrinkage_8", "multimodal_transition",
                    "multimodal_nearest_prediction", "multimodal_provenance_transition",
                ):
                    metrics = report["results"][noise][threshold][method]
                    self.assertEqual(metrics["trial_count"], 640)
                    self.assertEqual(metrics["known_trial_count"], 320)
                    self.assertEqual(metrics["novel_trial_count"], 320)
                    self.assertEqual(len(metrics["per_scenario_family"]), 2)
                    self.assertEqual(set(metrics["per_scenario_phase_metrics"]), {
                        "known_pre", "novel_a", "novel_b", "known_post",
                    })
                    self.assertTrue(metrics["model_state_persisted_across_scenarios_within_family"])
                    self.assertFalse(metrics["model_state_reset_between_scenarios"])
                    if method == "multimodal_provenance_transition":
                        self.assertGreater(metrics["mode_diagnostic_count"], 0)
                        self.assertGreater(
                            metrics["prediction_prior_source_counts"].get("signature_local", 0), 0
                        )


    def test_matched_signature_residual_gate_diagnostics(self):
        """Measure residual, uncertainty and both novelty gates without changing the learner."""
        captured = []
        active_phase = {"value": None}
        original_update = _MultiModalHierarchicalModel.update

        def spy_update(model, before, action, after, measured_outcome=None):
            prediction = model.predict(before, action)
            result = original_update(model, before, action, after, measured_outcome)
            error = float(result["prediction_error"])
            uncertainty = float(prediction.energy_uncertainty)
            captured.append({
                "phase": active_phase["value"],
                "action": model._action_token(action),
                "absolute_error": abs(error),
                "uncertainty": uncertainty,
                "normalized_surprise": abs(error) / max(uncertainty, 1e-9),
                "absolute_gate": abs(error) > model.novelty_absolute_threshold,
                "sigma_gate": abs(error) / max(uncertainty, 1e-9) > model.novelty_sigma_threshold,
                "energy_novelty": (
                    abs(error) > model.novelty_absolute_threshold
                    and abs(error) / max(uncertainty, 1e-9) > model.novelty_sigma_threshold
                ),
                "affordance_error": result["affordance_prediction_error"],
                "mode_distance": float(result.get("mode_distance", abs(error))),
                "mode_threshold": float(result.get("mode_threshold", max(
                    model.novelty_absolute_threshold,
                    model.novelty_sigma_threshold * uncertainty,
                ))),
                "mode_gate": (
                    float(result.get("mode_distance", abs(error)))
                    > float(result.get("mode_threshold", max(
                        model.novelty_absolute_threshold,
                        model.novelty_sigma_threshold * uncertainty,
                    )))
                ),
                "novelty_detected": result["novelty_detected"],
            })
            return result

        with patch.object(_MultiModalHierarchicalModel, "update", new=spy_update):
            # Each seed is an independent replication; preserve model state only
            # across ordered scenarios within the same family and replication.
            for noise in (0.005, 0.04):
                for seed in (11, 23, 37, 53, 71):
                    for family_id in ("family-a", "family-b"):
                        model = _train_multimodal_model(0.005, seed=2991)
                        model.novelty_sigma_threshold = 1.0
                        family_scenarios = [
                            item for item in MATCHED_SIGNATURE_STATEFUL_EVALUATION_SCENARIOS
                            if item.family_id == family_id
                        ]
                        for scenario in family_scenarios:
                            active_phase["value"] = MATCHED_SIGNATURE_STATEFUL_PHASE_BY_SCENARIO_ID[
                                scenario.scenario_id
                            ]
                            _run_trial(
                                "multimodal_transition",
                                scenario,
                                seed=seed,
                                trained_online=model,
                                noise_std=noise,
                                copy_trained_online=False,
                            )

        summary = {}
        for row in captured:
            key = (row["phase"], row["action"])
            item = summary.setdefault(key, {
                "count": 0, "absolute_error_sum": 0.0, "uncertainty_sum": 0.0,
                "normalized_surprise_sum": 0.0, "mode_distance_sum": 0.0,
                "mode_threshold_sum": 0.0, "absolute_gate_count": 0,
                "sigma_gate_count": 0, "energy_novelty_count": 0,
                "mode_gate_count": 0, "affordance_error_count": 0, "novelty_count": 0,
            })
            item["count"] += 1
            item["absolute_error_sum"] += row["absolute_error"]
            item["uncertainty_sum"] += row["uncertainty"]
            item["normalized_surprise_sum"] += row["normalized_surprise"]
            item["mode_distance_sum"] += row["mode_distance"]
            item["mode_threshold_sum"] += row["mode_threshold"]
            item["mode_gate_count"] += int(row["mode_gate"])
            item["absolute_gate_count"] += int(row["absolute_gate"])
            item["sigma_gate_count"] += int(row["sigma_gate"])
            item["energy_novelty_count"] += int(row["energy_novelty"])
            item["affordance_error_count"] += int(row["affordance_error"] is True)
            item["novelty_count"] += int(row["novelty_detected"])
        result = {}
        for (phase, action), item in sorted(summary.items()):
            count = item["count"]
            result.setdefault(phase, {})[action] = {
                "count": count,
                "mean_absolute_error": item["absolute_error_sum"] / count,
                "mean_uncertainty": item["uncertainty_sum"] / count,
                "mean_normalized_surprise": item["normalized_surprise_sum"] / count,
                "mean_mode_distance": item["mode_distance_sum"] / count,
                "mean_mode_threshold": item["mode_threshold_sum"] / count,
                "mode_gate_rate": item["mode_gate_count"] / count,
                "absolute_gate_rate": item["absolute_gate_count"] / count,
                "sigma_gate_rate": item["sigma_gate_count"] / count,
                "energy_novelty_rate": item["energy_novelty_count"] / count,
                "affordance_error_rate": item["affordance_error_count"] / count,
                "novelty_rate": item["novelty_count"] / count,
            }
        print("STAGE_C_MATCHED_SIGNATURE_RESIDUAL_GATES=" + json.dumps(result, sort_keys=True))
        self.assertGreater(len(captured), 0)
        self.assertGreaterEqual(len(captured), 2 * 2 * 4 * 5)
        self.assertEqual(set(result), {"known_pre", "known_post", "novel_a", "novel_b"})
        self.assertTrue(all(
            values["count"] > 0
            for phase_values in result.values() for values in phase_values.values()
        ))

    def test_matched_signature_provenance_and_absolute_gate_sweep(self):
        """Compare pooled vs signature-matched priors across absolute novelty floors."""
        captured = []
        trial_results = []
        active = {"phase": None}

        original_update = _MultiModalHierarchicalModel.update

        def spy_update(model, before, action, after, measured_outcome=None):
            result = original_update(model, before, action, after, measured_outcome)
            captured.append({
                "configuration": active["configuration"],
                "noise": active["noise"],
                "phase": active["phase"],
                "action": model._action_token(action),
                "mode_distance": float(result.get("mode_distance", 0.0)),
                "mode_threshold": float(result.get("mode_threshold", 0.0)),
                "mode_gate": bool(
                    float(result.get("mode_distance", 0.0))
                    > float(result.get("mode_threshold", 0.0))
                ),
            })
            return result

        configurations = [
            (training_noise, provenance_aware, absolute_threshold)
            for training_noise in (0.005, 0.04)
            for provenance_aware in (False, True)
            for absolute_threshold in (0.02, 0.05, 0.10)
        ]
        with patch.object(_MultiModalHierarchicalModel, "update", new=spy_update):
            for training_noise, provenance_aware, absolute_threshold in configurations:
                config_key = (
                    f"train_noise={training_noise:.3f};"
                    f"provenance={int(provenance_aware)};"
                    f"absolute={absolute_threshold:.2f}"
                )
                for noise in (0.005, 0.04):
                    for seed in (11, 23, 37, 53, 71, 89, 101, 127, 149, 173, 197, 223, 251, 277, 307, 331, 359, 383, 409, 433):
                        for family_id in ("family-a", "family-b"):
                            # Fresh model per independent seed/noise/family/configuration.
                            model = _train_multimodal_model(
                                training_noise,
                                seed=seed + 100_000,
                                provenance_aware=provenance_aware,
                            )
                            model.novelty_absolute_threshold = absolute_threshold
                            model.novelty_sigma_threshold = 1.0
                            family_scenarios = [
                                item for item in MATCHED_SIGNATURE_STATEFUL_EVALUATION_SCENARIOS
                                if item.family_id == family_id
                            ]
                            for scenario in family_scenarios:
                                phase = MATCHED_SIGNATURE_STATEFUL_PHASE_BY_SCENARIO_ID[
                                    scenario.scenario_id
                                ]
                                active["configuration"] = config_key
                                active["noise"] = noise
                                active["phase"] = phase
                                trial = _run_trial(
                                    "multimodal_transition",
                                    scenario,
                                    seed=seed,
                                    trained_online=model,
                                    noise_std=noise,
                                    copy_trained_online=False,
                                )
                                detection_step = trial["novelty_detection_step"]
                                first_detection_action = (
                                    trial["actions"][detection_step - 1]
                                    if detection_step is not None else None
                                )
                                trial_results.append({
                                    "configuration": config_key,
                                    "noise": noise,
                                    "phase": phase,
                                    "seed": seed,
                                    "family_id": family_id,
                                    "scenario_id": scenario.scenario_id,
                                    "first_detection_action": first_detection_action,
                                    "expected_novelty": scenario.expected_novelty,
                                    "novelty_detected": bool(trial["novelty_detected"]),
                                })

        report = {}
        for row in trial_results:
            noise_key = f"{row['noise']:.3f}"
            bucket = report.setdefault(row["configuration"], {}).setdefault(
                noise_key, {},
            ).setdefault(
                row["phase"],
                {"known": 0, "known_false_positive": 0, "novel": 0, "novel_detected": 0},
            )
            if row["expected_novelty"]:
                bucket["novel"] += 1
                bucket["novel_detected"] += int(row["novelty_detected"])
            else:
                bucket["known"] += 1
                bucket["known_false_positive"] += int(row["novelty_detected"])

        for configuration, noise_buckets in report.items():
            for noise_key, phases in noise_buckets.items():
                for phase, bucket in phases.items():
                    bucket["false_positive_rate"] = (
                        bucket["known_false_positive"] / bucket["known"]
                        if bucket["known"] else None
                    )
                    bucket["novelty_recall"] = (
                        bucket["novel_detected"] / bucket["novel"]
                        if bucket["novel"] else None
                    )

        gate_summary = {}
        for row in captured:
            key = (
                row["configuration"], f"{row['noise']:.3f}",
                row["phase"], row["action"],
            )
            bucket = gate_summary.setdefault(key, {
                "count": 0, "mode_gate_count": 0,
                "mode_distance_sum": 0.0, "mode_threshold_sum": 0.0,
            })
            bucket["count"] += 1
            bucket["mode_gate_count"] += int(row["mode_gate"])
            bucket["mode_distance_sum"] += row["mode_distance"]
            bucket["mode_threshold_sum"] += row["mode_threshold"]

        gate_report = {}
        for (configuration, noise_key, phase, action), bucket in sorted(gate_summary.items()):
            count = bucket["count"]
            gate_report.setdefault(configuration, {}).setdefault(
                noise_key, {},
            ).setdefault(phase, {})[action] = {
                "count": count,
                "mode_gate_rate": bucket["mode_gate_count"] / count,
                "mean_mode_distance": bucket["mode_distance_sum"] / count,
                "mean_mode_threshold": bucket["mode_threshold_sum"] / count,
            }

        stratified = {}
        alarm_actions = {}
        for row in trial_results:
            config_key = row["configuration"]
            noise_key = f'{row["noise"]:.3f}'
            phase = row["phase"]
            expected_key = "known" if not row["expected_novelty"] else "novel"
            positive_key = "known_false_positive" if not row["expected_novelty"] else "novel_detected"
            for dimension in ("seed", "family_id", "scenario_id"):
                value = str(row[dimension])
                bucket = (
                    stratified.setdefault(config_key, {})
                    .setdefault(noise_key, {})
                    .setdefault(dimension, {})
                    .setdefault(value, {})
                    .setdefault(phase, {
                        "known": 0, "known_false_positive": 0,
                        "novel": 0, "novel_detected": 0,
                    })
                )
                bucket[expected_key] += 1
                bucket[positive_key] += int(row["novelty_detected"])
            action = row["first_detection_action"]
            if action is not None:
                bucket = (
                    alarm_actions.setdefault(config_key, {})
                    .setdefault(noise_key, {})
                    .setdefault(phase, {})
                    .setdefault(action, {
                        "known_false_positive": 0,
                        "novel_detected": 0,
                    })
                )
                bucket[positive_key] += 1

        print("STAGE_C_MATCHED_SIGNATURE_PROVENANCE_ABSOLUTE_GATE_SWEEP=" + json.dumps({
            "trial_metrics": report,
            "interaction_gate_metrics": gate_report,
            "stratified_trial_metrics": stratified,
            "first_detection_action_counts": alarm_actions,
        }, sort_keys=True))
        self.assertEqual(len(trial_results), 12 * 2 * 20 * 2 * 8)
        self.assertEqual(set(report), {
            f"train_noise={training_noise:.3f};"
            f"provenance={int(provenance_aware)};"
            f"absolute={absolute_threshold:.2f}"
            for training_noise in (0.005, 0.04)
            for provenance_aware in (False, True)
            for absolute_threshold in (0.02, 0.05, 0.10)
        })
        for noise_buckets in report.values():
            self.assertEqual(set(noise_buckets), {"0.005", "0.040"})
            for phases in noise_buckets.values():
                for phase, bucket in phases.items():
                    expected_count = "known" if phase.startswith("known_") else "novel"
                    other_count = "novel" if expected_count == "known" else "known"
                    self.assertEqual(bucket[expected_count], 80, (phase, bucket))
                    self.assertEqual(bucket[other_count], 0, (phase, bucket))
        self.assertTrue(all(bucket["count"] > 0 for bucket in gate_summary.values()))

    def test_h1_known_pre_residual_diagnostics_use_paired_noise_draws(self):
        """Trace every action on known H1 controls under paired low/high measurement noise."""
        rows = []
        seeds = (11, 23, 37, 53, 71, 89, 101, 127, 149, 173,
                 197, 223, 251, 277, 307, 331, 359, 383, 409, 433)
        scenarios = [
            scenario for scenario in MATCHED_SIGNATURE_STATEFUL_EVALUATION_SCENARIOS
            if not scenario.expected_novelty
            and MATCHED_SIGNATURE_STATEFUL_PHASE_BY_SCENARIO_ID[scenario.scenario_id] == "known_pre"
            and scenario.scenario_id.endswith("H1")
        ]
        self.assertEqual(len(scenarios), 2)
        configurations = [
            (training_noise, provenance_aware, absolute_threshold)
            for training_noise in (0.005, 0.04)
            for provenance_aware in (False, True)
            for absolute_threshold in (0.05, 0.10)
        ]
        for training_noise, provenance_aware, absolute_threshold in configurations:
            config_key = (
                f"train_noise={training_noise:.3f};"
                f"provenance={int(provenance_aware)};"
                f"absolute={absolute_threshold:.2f}"
            )
            for seed in seeds:
                standard_draws = tuple(
                    random.Random(seed + 500_000 + index).gauss(0.0, 1.0)
                    for index in range(len(ACTION_SEQUENCE))
                )
                for scenario in scenarios:
                    model = _train_multimodal_model(
                        training_noise,
                        seed=seed + 100_000,
                        provenance_aware=provenance_aware,
                    )
                    model.novelty_absolute_threshold = absolute_threshold
                    model.novelty_sigma_threshold = 1.0
                    for noise in (0.005, 0.04):
                        trial = _run_trial(
                            "multimodal_transition",
                            scenario,
                            seed=seed,
                            trained_online=model,
                            noise_std=noise,
                            copy_trained_online=True,
                            capture_interaction_trace=True,
                            standard_noise_draws=standard_draws,
                            stop_on_novelty=False,
                        )
                        self.assertEqual(len(trial["interaction_trace"]), len(ACTION_SEQUENCE))
                        self.assertFalse(trial["stopped_after_novelty"])
                        for step, interaction in enumerate(trial["interaction_trace"]):
                            rows.append({
                                "configuration": config_key,
                                "noise": noise,
                                "seed": seed,
                                "family_id": scenario.family_id,
                                "scenario_id": scenario.scenario_id,
                                "step": step,
                                **interaction,
                            })

        summary = {}
        for row in rows:
            key = (row["configuration"], f'{row["noise"]:.3f}', row["action"])
            bucket = summary.setdefault(key, {
                "count": 0, "false_alarm_count": 0, "mode_gate_count": 0,
                "residual_abs_sum": 0.0, "noise_abs_sum": 0.0,
                "uncertainty_sum": 0.0, "mode_distance_sum": 0.0,
                "mode_threshold_sum": 0.0, "mode_count": 0,
            })
            bucket["count"] += 1
            bucket["false_alarm_count"] += int(row["novelty_detected"])
            bucket["mode_gate_count"] += int(bool(row["mode_gate"]))
            bucket["residual_abs_sum"] += row["absolute_residual"]
            bucket["noise_abs_sum"] += abs(row["noise_delta"])
            bucket["uncertainty_sum"] += row["prediction_uncertainty"]
            if row["mode_distance"] is not None:
                bucket["mode_count"] += 1
                bucket["mode_distance_sum"] += row["mode_distance"]
                bucket["mode_threshold_sum"] += row["mode_threshold"]

        report = {}
        for (configuration, noise, action), bucket in sorted(summary.items()):
            count = bucket["count"]
            report.setdefault(configuration, {}).setdefault(noise, {})[action] = {
                "attempts": count,
                "false_alarm_count": bucket["false_alarm_count"],
                "false_alarm_rate": bucket["false_alarm_count"] / count,
                "mode_gate_count": bucket["mode_gate_count"],
                "mean_absolute_residual": bucket["residual_abs_sum"] / count,
                "mean_absolute_noise": bucket["noise_abs_sum"] / count,
                "mean_prediction_uncertainty": bucket["uncertainty_sum"] / count,
                "mode_diagnostic_count": bucket["mode_count"],
                "mean_mode_distance": (
                    bucket["mode_distance_sum"] / bucket["mode_count"]
                    if bucket["mode_count"] else None
                ),
                "mean_mode_threshold": (
                    bucket["mode_threshold_sum"] / bucket["mode_count"]
                    if bucket["mode_count"] else None
                ),
            }

        print("STAGE_C_H1_PAIRED_NOISE_RESIDUAL_DIAGNOSTICS=" + json.dumps(report, sort_keys=True))
        self.assertEqual(len(rows), 2 * 4 * len(seeds) * len(scenarios) * 2 * len(ACTION_SEQUENCE))
        for configuration, noise_buckets in report.items():
            self.assertEqual(set(noise_buckets), {"0.005", "0.040"})
            for action_buckets in noise_buckets.values():
                self.assertEqual(set(action_buckets), set(ACTION_SEQUENCE))
                for metrics in action_buckets.values():
                    self.assertEqual(metrics["attempts"], len(seeds) * len(scenarios))
                    self.assertGreaterEqual(metrics["mean_absolute_noise"], 0.0)
                    self.assertGreaterEqual(metrics["mean_absolute_residual"], 0.0)
                    self.assertGreaterEqual(metrics["mean_prediction_uncertainty"], 0.0)

    def test_paired_noise_known_vs_novel_mode_distance_distributions(self):
        """Compare known and novel mode-distance distributions under paired measurement noise."""
        seeds = (457, 479, 503, 521, 547, 569, 587, 601, 617, 641,
                 661, 683, 701, 719, 743, 761, 787, 809, 827, 853)
        configurations = [
            (training_noise, provenance_aware)
            for training_noise in (0.005, 0.04)
            for provenance_aware in (False, True)
        ]
        rows = []
        trial_rows = []
        family_ids = ("family-a", "family-b")
        scenarios_by_family = {
            family_id: [
                scenario for scenario in MATCHED_SIGNATURE_STATEFUL_EVALUATION_SCENARIOS
                if scenario.family_id == family_id
            ]
            for family_id in family_ids
        }
        self.assertTrue(all(len(items) == 8 for items in scenarios_by_family.values()))

        for training_noise, provenance_aware in configurations:
            config_key = (
                f"train_noise={training_noise:.3f};"
                f"provenance={int(provenance_aware)};absolute=0.05"
            )
            for seed in seeds:
                for family_index, family_id in enumerate(family_ids):
                    base_model = _train_multimodal_model(
                        training_noise,
                        seed=seed + 100_000,
                        provenance_aware=provenance_aware,
                    )
                    models_by_noise = {
                        noise: deepcopy(base_model) for noise in (0.005, 0.04)
                    }
                    for scenario_index, scenario in enumerate(scenarios_by_family[family_id]):
                        phase = MATCHED_SIGNATURE_STATEFUL_PHASE_BY_SCENARIO_ID[
                            scenario.scenario_id
                        ]
                        standard_draws = tuple(
                            random.Random(
                                seed + 900_000 + family_index * 10_000
                                + scenario_index * 100 + action_index
                            ).gauss(0.0, 1.0)
                            for action_index in range(len(ACTION_SEQUENCE))
                        )
                        for noise in (0.005, 0.04):
                            model = models_by_noise[noise]
                            model.novelty_absolute_threshold = 0.05
                            model.novelty_sigma_threshold = 1.0
                            trial = _run_trial(
                                "multimodal_transition",
                                scenario,
                                seed=seed,
                                trained_online=model,
                                noise_std=noise,
                                copy_trained_online=False,
                                capture_interaction_trace=True,
                                standard_noise_draws=standard_draws,
                                stop_on_novelty=False,
                            )
                            trial_rows.append({
                                "configuration": config_key,
                                "noise": noise,
                                "phase": phase,
                                "seed": seed,
                                "family_id": family_id,
                                "scenario_id": scenario.scenario_id,
                                "expected_novelty": scenario.expected_novelty,
                                "novelty_detected": bool(trial["novelty_detected"]),
                            })
                            for interaction in trial["interaction_trace"]:
                                rows.append({
                                    "configuration": config_key,
                                    "noise": noise,
                                    "phase": phase,
                                    "seed": seed,
                                    "family_id": family_id,
                                    "scenario_id": scenario.scenario_id,
                                    "expected_novelty": scenario.expected_novelty,
                                    **interaction,
                                })

        trial_summary = {}
        for row in trial_rows:
            noise_key = f'{row["noise"]:.3f}'
            bucket = (
                trial_summary.setdefault(row["configuration"], {})
                .setdefault(noise_key, {})
                .setdefault(row["phase"], {
                    "known": 0, "known_false_positive": 0,
                    "novel": 0, "novel_detected": 0,
                })
            )
            if row["expected_novelty"]:
                bucket["novel"] += 1
                bucket["novel_detected"] += int(row["novelty_detected"])
            else:
                bucket["known"] += 1
                bucket["known_false_positive"] += int(row["novelty_detected"])

        action_summary = {}
        for row in rows:
            noise_key = f'{row["noise"]:.3f}'
            key = (
                row["configuration"], noise_key, row["phase"], row["action"],
                "novel" if row["expected_novelty"] else "known",
            )
            bucket = action_summary.setdefault(key, {
                "count": 0, "mode_gate_count": 0, "mode_distances": [],
                "absolute_residual_sum": 0.0, "prediction_uncertainty_sum": 0.0,
            })
            bucket["count"] += 1
            bucket["mode_gate_count"] += int(bool(row["mode_gate"]))
            bucket["mode_distances"].append(float(row["mode_distance"]))
            bucket["absolute_residual_sum"] += float(row["absolute_residual"])
            bucket["prediction_uncertainty_sum"] += float(row["prediction_uncertainty"])

        def percentile(values, fraction):
            ordered = sorted(values)
            return ordered[min(len(ordered) - 1, int(math.ceil(fraction * len(ordered))) - 1)]

        action_report = {}
        for (configuration, noise, phase, action, label), bucket in sorted(action_summary.items()):
            distances = bucket["mode_distances"]
            count = bucket["count"]
            action_report.setdefault(configuration, {}).setdefault(
                noise, {},
            ).setdefault(phase, {}).setdefault(action, {})[label] = {
                "count": count,
                "mode_gate_count": bucket["mode_gate_count"],
                "mode_gate_rate": bucket["mode_gate_count"] / count,
                "mode_distance_mean": sum(distances) / count,
                "mode_distance_p10": percentile(distances, 0.10),
                "mode_distance_p50": percentile(distances, 0.50),
                "mode_distance_p90": percentile(distances, 0.90),
                "mean_absolute_residual": bucket["absolute_residual_sum"] / count,
                "mean_prediction_uncertainty": bucket["prediction_uncertainty_sum"] / count,
            }

        trial_report = {}
        for configuration, noise_buckets in trial_summary.items():
            for noise, phases in noise_buckets.items():
                for phase, bucket in phases.items():
                    known = bucket["known"]
                    novel = bucket["novel"]
                    fp = bucket["known_false_positive"]
                    tp = bucket["novel_detected"]
                    trial_report.setdefault(configuration, {}).setdefault(noise, {})[phase] = {
                        **bucket,
                        "false_positive_rate": fp / known if known else None,
                        "false_positive_rate_wilson_95": (
                            _wilson_interval(fp, known) if known else None
                        ),
                        "novelty_recall": tp / novel if novel else None,
                        "novelty_recall_wilson_95": (
                            _wilson_interval(tp, novel) if novel else None
                        ),
                    }

        paired_observations = {}
        for row in rows:
            key = (
                row["configuration"], row["seed"], row["family_id"],
                row["scenario_id"], row["action"],
            )
            bucket = paired_observations.setdefault(key, {
                "phase": row["phase"],
                "expected_novelty": row["expected_novelty"],
                "by_noise": {},
            })
            bucket["by_noise"][f'{row["noise"]:.3f}'] = {
                "mode_distance": float(row["mode_distance"]),
                "mode_threshold": float(row["mode_threshold"]),
                "prediction_uncertainty": float(row["prediction_uncertainty"]),
                "absolute_residual": float(row["absolute_residual"]),
            }

        paired_summary = {}
        paired_rows = []
        for (configuration, seed, family_id, scenario_id, action), bucket in sorted(
            paired_observations.items()
        ):
            self.assertEqual(set(bucket["by_noise"]), {"0.005", "0.040"})
            low = bucket["by_noise"]["0.005"]
            high = bucket["by_noise"]["0.040"]
            label = "novel" if bucket["expected_novelty"] else "known"
            paired_rows.append({
                "configuration": configuration,
                "phase": bucket["phase"],
                "action": action,
                "label": label,
                "mode_distance_delta": high["mode_distance"] - low["mode_distance"],
                "mode_threshold_delta": high["mode_threshold"] - low["mode_threshold"],
                "low_threshold_normalized_mode_distance": (
                    low["mode_distance"] / max(low["mode_threshold"], 1e-9)
                ),
                "high_threshold_normalized_mode_distance": (
                    high["mode_distance"] / max(high["mode_threshold"], 1e-9)
                ),
                "uncertainty_delta": (
                    high["prediction_uncertainty"] - low["prediction_uncertainty"]
                ),
                "residual_delta": high["absolute_residual"] - low["absolute_residual"],
                "low_normalized_mode_distance": (
                    low["mode_distance"] / max(low["prediction_uncertainty"], 1e-9)
                ),
                "high_normalized_mode_distance": (
                    high["mode_distance"] / max(high["prediction_uncertainty"], 1e-9)
                ),
            })

        for row in paired_rows:
            key = (
                row["configuration"], row["phase"], row["action"], row["label"],
            )
            bucket = paired_summary.setdefault(key, {
                "count": 0, "mode_distance_deltas": [],
                "mode_threshold_deltas": [],
                "uncertainty_deltas": [], "residual_deltas": [],
                "positive_mode_distance_deltas": 0,
                "low_normalized_mode_distances": [],
                "high_normalized_mode_distances": [],
                "low_threshold_normalized_mode_distances": [],
                "high_threshold_normalized_mode_distances": [],
            })
            bucket["count"] += 1
            bucket["mode_distance_deltas"].append(row["mode_distance_delta"])
            bucket["mode_threshold_deltas"].append(row["mode_threshold_delta"])
            bucket["uncertainty_deltas"].append(row["uncertainty_delta"])
            bucket["residual_deltas"].append(row["residual_delta"])
            bucket["positive_mode_distance_deltas"] += int(
                row["mode_distance_delta"] > 0
            )
            bucket["low_normalized_mode_distances"].append(
                row["low_normalized_mode_distance"]
            )
            bucket["high_normalized_mode_distances"].append(
                row["high_normalized_mode_distance"]
            )
            bucket["low_threshold_normalized_mode_distances"].append(
                row["low_threshold_normalized_mode_distance"]
            )
            bucket["high_threshold_normalized_mode_distances"].append(
                row["high_threshold_normalized_mode_distance"]
            )

        def paired_percentile(values, fraction):
            ordered = sorted(values)
            return ordered[min(len(ordered) - 1, int(math.ceil(fraction * len(ordered))) - 1)]

        paired_report = {}
        for (configuration, phase, action, label), bucket in sorted(paired_summary.items()):
            deltas = bucket["mode_distance_deltas"]
            count = bucket["count"]
            paired_report.setdefault(configuration, {}).setdefault(phase, {}).setdefault(
                action, {},
            )[label] = {
                "count": count,
                "mean_mode_distance_delta": sum(deltas) / count,
                "mean_mode_threshold_delta": (
                    sum(bucket["mode_threshold_deltas"]) / count
                ),
                "mode_distance_delta_p10": paired_percentile(deltas, 0.10),
                "mode_distance_delta_p50": paired_percentile(deltas, 0.50),
                "mode_distance_delta_p90": paired_percentile(deltas, 0.90),
                "positive_mode_distance_delta_rate": (
                    bucket["positive_mode_distance_deltas"] / count
                ),
                "mean_uncertainty_delta": sum(bucket["uncertainty_deltas"]) / count,
                "mean_residual_delta": sum(bucket["residual_deltas"]) / count,
                "mean_low_normalized_mode_distance": (
                    sum(bucket["low_normalized_mode_distances"]) / count
                ),
                "mean_high_normalized_mode_distance": (
                    sum(bucket["high_normalized_mode_distances"]) / count
                ),
                "mean_low_threshold_normalized_mode_distance": (
                    sum(bucket["low_threshold_normalized_mode_distances"]) / count
                ),
                "mean_high_threshold_normalized_mode_distance": (
                    sum(bucket["high_threshold_normalized_mode_distances"]) / count
                ),
            }

        print("STAGE_C_PAIRED_KNOWN_NOVEL_MODE_DISTANCE_DISTRIBUTIONS=" + json.dumps({
            "trial_metrics": trial_report,
            "action_mode_distance_metrics": action_report,
            "paired_noise_delta_metrics": paired_report,
        }, sort_keys=True))
        self.assertEqual(len(trial_rows), 4 * 2 * len(seeds) * 2 * 8)
        self.assertEqual(len(rows), len(trial_rows) * len(ACTION_SEQUENCE))
        self.assertEqual(len(paired_rows), 4 * len(seeds) * 2 * 8 * len(ACTION_SEQUENCE))
        for config_phases in paired_report.values():
            self.assertEqual(set(config_phases), {"known_pre", "known_post", "novel_a", "novel_b"})
            for phase, phase_actions in config_phases.items():
                expected_label = "novel" if phase in {"novel_a", "novel_b"} else "known"
                self.assertEqual(set(phase_actions), set(ACTION_SEQUENCE))
                for action_labels in phase_actions.values():
                    self.assertEqual(set(action_labels), {expected_label})
                    self.assertEqual(action_labels[expected_label]["count"], 80)
        self.assertEqual(set(trial_report), {
            f"train_noise={training_noise:.3f};"
            f"provenance={int(provenance_aware)};absolute=0.05"
            for training_noise, provenance_aware in configurations
        })
        for noise_buckets in trial_report.values():
            self.assertEqual(set(noise_buckets), {"0.005", "0.040"})
            for phases in noise_buckets.values():
                self.assertEqual(set(phases), {"known_pre", "known_post", "novel_a", "novel_b"})
                for phase, metrics in phases.items():
                    if phase.startswith("known_"):
                        self.assertEqual(metrics["known"], 80, (phase, metrics))
                        self.assertEqual(metrics["novel"], 0, (phase, metrics))
                        self.assertIsNone(metrics["novelty_recall"])
                    else:
                        self.assertEqual(metrics["known"], 0, (phase, metrics))
                        self.assertEqual(metrics["novel"], 80, (phase, metrics))
                        self.assertIsNone(metrics["false_positive_rate"])
        for config_buckets in action_report.values():
            for noise_buckets in config_buckets.values():
                for phase, action_buckets in noise_buckets.items():
                    expected_label = "novel" if phase.startswith("novel_") else "known"
                    self.assertEqual(set(action_buckets), set(ACTION_SEQUENCE))
                    for label_metrics in action_buckets.values():
                        self.assertEqual(set(label_metrics), {expected_label})
                        self.assertEqual(label_metrics[expected_label]["count"], 80)

    def test_crossed_signature_mechanics_grid_reports_pair_and_profile_metrics(self):
        scenarios = CROSSED_COLD_START_EVALUATION_SCENARIOS
        self.assertEqual(len(CROSSED_COLD_START_SIGNATURE_MECHANIC_PAIRS), 12)
        self.assertEqual(len(scenarios), 48)

        scenarios_by_pair = {}
        signature_profiles = {}
        profile_signatures = {}
        for scenario in scenarios:
            scenarios_by_pair.setdefault(scenario.family_id, []).append(scenario)

        self.assertEqual(len(scenarios_by_pair), 12)
        for family_id, pair_scenarios in scenarios_by_pair.items():
            self.assertEqual(len(pair_scenarios), 4, family_id)
            self.assertEqual(len({
                (item.appearance, item.surface_hint) for item in pair_scenarios
            }), 1)
            known = [item for item in pair_scenarios if not item.expected_novelty]
            novel = [item for item in pair_scenarios if item.expected_novelty]
            self.assertEqual(len(known), 2)
            self.assertEqual(len(novel), 2)
            self.assertEqual(
                {(item.raw_effect, item.processed_effect, item.processing_cost)
                 for item in known},
                {(-0.10, 0.20, 0.05), (-0.10, -0.20, 0.05)},
            )
            profiles = {
                (item.raw_effect, abs(item.processed_effect), item.processing_cost)
                for item in novel
            }
            self.assertEqual(len(profiles), 1)
            profile = next(iter(profiles))
            signature = (pair_scenarios[0].appearance, pair_scenarios[0].surface_hint)
            signature_profiles.setdefault(signature, set()).add(profile)
            profile_signatures.setdefault(profile, set()).add(signature)
            for item in pair_scenarios:
                self.assertLessEqual(abs(item.raw_effect), 0.25)
                self.assertLessEqual(abs(item.processed_effect), 0.25)

        self.assertEqual(len(signature_profiles), 6)
        self.assertTrue(all(len(profiles) == 2 for profiles in signature_profiles.values()))
        self.assertEqual(len(profile_signatures), 6)
        self.assertTrue(all(len(signatures) == 2 for signatures in profile_signatures.values()))

        report = evaluate_hierarchical_shrinkage_sweep(
            noise_levels=(0.005, 0.02, 0.04),
            sigma_thresholds=(1.0, 1.2, 1.4),
            prior_strengths=(1.0, 4.0, 8.0),
            training_noise_std=0.005,
            seeds=(11, 23, 37, 53, 71),
            evaluation_scenarios=scenarios,
            episodes_per_replication=8,
        )
        print("STAGE_C_CROSSED_SIGNATURE_MECHANIC_SWEEP=" + json.dumps(report, sort_keys=True))
        self.assertEqual(report["scenario_count"], 48)
        self.assertEqual(report["first_encounter_known_scenario_count"], 24)
        self.assertEqual(report["first_encounter_novel_scenario_count"], 24)
        self.assertEqual(report["replication_count"], 5)
        self.assertEqual(report["episodes_per_replication"], 8)
        self.assertEqual(report["episodes_per_scenario"], 40)

        for level in ("0.005", "0.02", "0.04"):
            for threshold in ("1.0", "1.2", "1.4"):
                for method in (
                    "online_transition",
                    "action_fallback_transition",
                    "hierarchical_shrinkage_1",
                    "hierarchical_shrinkage_4",
                    "hierarchical_shrinkage_8",
                ):
                    metrics = report["results"][level][threshold][method]
                    self.assertEqual(metrics["trial_count"], 1920)
                    self.assertEqual(metrics["known_trial_count"], 960)
                    self.assertEqual(metrics["novel_trial_count"], 960)
                    self.assertEqual(metrics["first_encounter_metrics"]["trial_count"], 240)
                    self.assertEqual(metrics["first_encounter_metrics"]["known_trial_count"], 120)
                    self.assertEqual(metrics["first_encounter_metrics"]["novel_trial_count"], 120)
                    self.assertEqual(metrics["post_adaptation_metrics"]["trial_count"], 1680)
                    self.assertEqual(metrics["post_adaptation_metrics"]["known_trial_count"], 840)
                    self.assertEqual(metrics["post_adaptation_metrics"]["novel_trial_count"], 840)
                    self.assertEqual(len(metrics["per_visible_signature"]), 6)
                    self.assertEqual(len(metrics["per_signature_mechanic_pair"]), 12)
                    self.assertEqual(len(metrics["per_novel_mechanic_profile"]), 6)
                    for signature in metrics["per_visible_signature"].values():
                        self.assertEqual(signature["trial_count"], 320)
                        self.assertEqual(signature["known_trial_count"], 160)
                        self.assertEqual(signature["novel_trial_count"], 160)
                        self.assertEqual(signature["first_encounter_metrics"]["trial_count"], 40)
                        self.assertEqual(signature["post_adaptation_metrics"]["trial_count"], 280)
                    for pair in metrics["per_signature_mechanic_pair"].values():
                        self.assertEqual(pair["trial_count"], 160)
                        self.assertEqual(pair["known_trial_count"], 80)
                        self.assertEqual(pair["novel_trial_count"], 80)
                        self.assertEqual(pair["first_encounter_metrics"]["trial_count"], 20)
                        self.assertEqual(pair["post_adaptation_metrics"]["trial_count"], 140)
                    for profile in metrics["per_novel_mechanic_profile"].values():
                        self.assertEqual(profile["signature_count"], 2)
                        self.assertEqual(profile["trial_count"], 320)
                        self.assertEqual(profile["known_trial_count"], 160)
                        self.assertEqual(profile["novel_trial_count"], 160)
                        self.assertEqual(profile["first_encounter_metrics"]["trial_count"], 40)
                        self.assertEqual(profile["post_adaptation_metrics"]["trial_count"], 280)
                    for replication in metrics["per_replication_metrics"]:
                        self.assertEqual(replication["trial_count"], 384)
                        self.assertEqual(replication["known_trial_count"], 192)
                        self.assertEqual(replication["novel_trial_count"], 192)
                    for episode in metrics["per_adaptation_episode_metrics"]:
                        self.assertEqual(episode["trial_count"], 240)
                        self.assertEqual(episode["known_trial_count"], 120)
                        self.assertEqual(episode["novel_trial_count"], 120)
                    self.assertTrue(metrics["model_state_persisted_within_scenario"])
                    self.assertTrue(metrics["model_state_reset_between_scenarios"])
                    self.assertTrue(metrics["model_state_reset_between_replications"])
                    self.assertLessEqual(metrics["mean_interactions"], 3)

        self.assertFalse(report["hidden_family_labels_used_by_learner"])
        self.assertFalse(report["expected_novelty_labels_used_by_learner"])
        self.assertFalse(report["production_predictor_modified"])

    def test_broad_hierarchical_sweep_reports_signature_and_seed_breakdowns(self):
        report = evaluate_hierarchical_shrinkage_sweep(
            noise_levels=(0.005, 0.02, 0.04),
            sigma_thresholds=(1.0, 1.2, 1.4),
            prior_strengths=(1.0, 4.0, 8.0),
            training_noise_std=0.005,
            seeds=(11, 23, 37, 53, 71),
            evaluation_scenarios=BROAD_COLD_START_EVALUATION_SCENARIOS,
            episodes_per_replication=8,
        )
        print("STAGE_C_BROAD_SIGNATURE_SEED_SWEEP=" + json.dumps(report, sort_keys=True))
        self.assertEqual(report["scenario_count"], 24)
        self.assertEqual(report["first_encounter_known_scenario_count"], 12)
        self.assertEqual(report["first_encounter_novel_scenario_count"], 12)
        self.assertEqual(report["seed_count"], 5)
        self.assertEqual(report["replication_count"], 5)
        self.assertEqual(report["episodes_per_replication"], 8)
        self.assertEqual(report["episodes_per_scenario"], 40)
        self.assertEqual(len(BROAD_COLD_START_EVALUATION_SCENARIOS), 24)
        for level in ("0.005", "0.02", "0.04"):
            for threshold in ("1.0", "1.2", "1.4"):
                for method in (
                    "online_transition",
                    "action_fallback_transition",
                    "hierarchical_shrinkage_1",
                    "hierarchical_shrinkage_4",
                    "hierarchical_shrinkage_8",
                ):
                    metrics = report["results"][level][threshold][method]
                    self.assertEqual(metrics["trial_count"], 960)
                    self.assertEqual(metrics["known_trial_count"], 480)
                    self.assertEqual(metrics["novel_trial_count"], 480)
                    self.assertEqual(metrics["first_encounter_metrics"]["trial_count"], 120)
                    self.assertEqual(metrics["first_encounter_metrics"]["known_trial_count"], 60)
                    self.assertEqual(metrics["first_encounter_metrics"]["novel_trial_count"], 60)
                    self.assertEqual(metrics["post_adaptation_metrics"]["trial_count"], 840)
                    self.assertEqual(metrics["post_adaptation_metrics"]["known_trial_count"], 420)
                    self.assertEqual(metrics["post_adaptation_metrics"]["novel_trial_count"], 420)
                    self.assertEqual(len(metrics["per_visible_signature"]), 6)
                    self.assertEqual(len(metrics["per_replication_metrics"]), 5)
                    self.assertEqual(len(metrics["per_adaptation_episode_metrics"]), 8)
                    for signature in metrics["per_visible_signature"].values():
                        self.assertEqual(signature["trial_count"], 160)
                        self.assertEqual(signature["known_trial_count"], 80)
                        self.assertEqual(signature["novel_trial_count"], 80)
                        self.assertEqual(signature["first_encounter_metrics"]["trial_count"], 20)
                        self.assertEqual(signature["post_adaptation_metrics"]["trial_count"], 140)
                    for replication in metrics["per_replication_metrics"]:
                        self.assertEqual(replication["trial_count"], 192)
                        self.assertEqual(replication["known_trial_count"], 96)
                        self.assertEqual(replication["novel_trial_count"], 96)
                    for episode in metrics["per_adaptation_episode_metrics"]:
                        self.assertEqual(episode["trial_count"], 120)
                        self.assertEqual(episode["known_trial_count"], 60)
                        self.assertEqual(episode["novel_trial_count"], 60)
                    self.assertTrue(metrics["model_state_persisted_within_scenario"])
                    self.assertTrue(metrics["model_state_reset_between_scenarios"])
                    self.assertLessEqual(metrics["mean_interactions"], 3)
        self.assertFalse(report["hidden_family_labels_used_by_learner"])
        self.assertFalse(report["expected_novelty_labels_used_by_learner"])
        self.assertFalse(report["production_predictor_modified"])

    def test_run_trial_can_reuse_online_model_state_across_episodes(self):
        class FakeWorld:
            def __init__(self):
                self.step_count = 0

            def observation(self):
                return {"step": self.step_count}

            def step(self, action):
                self.step_count += 1
                return SimpleNamespace(
                    observation={"step": self.step_count},
                    outcome={"energy_delta": 0.0},
                )

        class PersistentPredictor:
            def __init__(self):
                self.update_count = 0

            def predict(self, before, action):
                return SimpleNamespace(
                    predicted_energy_delta=0.0,
                    energy_uncertainty=0.1,
                )

            def update(self, before, action, after, measured):
                self.update_count += 1
                return {
                    "affordance_prediction_error": None,
                    "novelty_detected": False,
                }

        predictor = PersistentPredictor()
        known = COLD_START_EVALUATION_SCENARIOS[0]
        with patch("v3_stage_c_comparison._build_world", side_effect=lambda scenario: FakeWorld()):
            with patch("v3_stage_c_comparison._action_for", side_effect=lambda world, token: token):
                for seed in (11, 23):
                    _run_trial(
                        "online_transition", known, seed=seed,
                        trained_online=predictor, noise_std=0.0,
                        copy_trained_online=False,
                    )
                self.assertEqual(predictor.update_count, 6)
                _run_trial(
                    "online_transition", known, seed=37,
                    trained_online=predictor, noise_std=0.0,
                )
                self.assertEqual(predictor.update_count, 6)

    def test_action_fallback_sweep_rejects_duplicate_seeds(self):
        with self.assertRaises(ValueError):
            evaluate_action_fallback_sweep(seeds=(11, 11))

    def test_cold_start_threshold_sweep_rejects_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            evaluate_cold_start_novelty_sweep(sigma_thresholds=())
        with self.assertRaises(ValueError):
            evaluate_cold_start_novelty_sweep(sigma_thresholds=(1.4, 1.4))
        with self.assertRaises(ValueError):
            evaluate_cold_start_novelty_sweep(sigma_thresholds=(0.0,))
        with self.assertRaises(ValueError):
            evaluate_cold_start_novelty_sweep(sigma_thresholds=(True,))
        with self.assertRaises(ValueError):
            evaluate_cold_start_novelty_sweep(noise_levels=(True,))


if __name__ == "__main__":
    unittest.main()
