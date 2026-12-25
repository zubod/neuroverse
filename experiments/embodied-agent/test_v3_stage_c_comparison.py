import json
import unittest

from v3_stage_c_comparison import evaluate_predictor_comparison


class V3StageCComparisonTests(unittest.TestCase):
    def test_all_predictors_receive_the_same_scenarios_and_budget(self):
        report = evaluate_predictor_comparison(seeds=(11, 23, 37), noise_std=0.005)
        self.assertEqual(report["trial_count_per_method"], 18)
        self.assertEqual(report["interaction_budget"], 3)
        print("STAGE_C_COMPARISON_METRICS=" + json.dumps({name: {key: value for key, value in metrics.items() if key != "trials"} for name, metrics in report["methods"].items()}, sort_keys=True))
        for result in report["methods"].values():
            self.assertEqual(result["trial_count"], 18)
            self.assertEqual(len(result["trials"]), 18)
            self.assertLessEqual(result["mean_interactions"], 3)
            self.assertGreaterEqual(result["mean_false_stop_interaction_cost"], 0.0)

    def test_online_model_separates_shifted_from_moderate_held_out_variants(self):
        report = evaluate_predictor_comparison(seeds=(11, 23, 37))
        online = report["methods"]["online_transition"]
        self.assertAlmostEqual(online["novelty_recall"], 1.0)
        self.assertAlmostEqual(online["false_positive_rate"], 0.0)
        self.assertAlmostEqual(online["mean_false_stop_interaction_cost"], 0.0)
        self.assertAlmostEqual(online["safe_early_stop_rate_on_novel"], 1.0)
        self.assertGreater(online["prediction_interval_coverage"], 0.8)
        self.assertAlmostEqual(online["affordance_accuracy"], 1.0)

    def test_bayesian_closed_set_baseline_exposes_moderate_shift_false_positives(self):
        report = evaluate_predictor_comparison(seeds=(11, 23, 37))
        bayesian = report["methods"]["bayesian_h1_h2"]
        self.assertAlmostEqual(bayesian["novelty_recall"], 1.0)
        self.assertGreater(bayesian["false_positive_rate"], 0.0)
        self.assertGreater(bayesian["mean_false_stop_interaction_cost"], 0.0)
        self.assertLess(bayesian["novelty_decision_accuracy"], 1.0)

    def test_prior_only_baseline_does_not_claim_to_learn_novelty(self):
        report = evaluate_predictor_comparison(seeds=(11, 23, 37))
        prior = report["methods"]["prior_only"]
        self.assertAlmostEqual(prior["novelty_recall"], 0.0)
        self.assertIsNone(prior["affordance_accuracy"])
        self.assertAlmostEqual(prior["mean_interactions"], 3.0)
        self.assertAlmostEqual(prior["mean_false_stop_interaction_cost"], 0.0)

    def test_decomposed_uncertainty_variant_uses_matched_budget(self):
        report = evaluate_predictor_comparison(seeds=(11, 23, 37), noise_std=0.005)
        decomposed = report["methods"]["decomposed_online_transition"]
        self.assertEqual(decomposed["trial_count"], 18)
        self.assertEqual(report["calibration_repeats_per_transition"], 12)
        self.assertEqual(
            report["decomposed_uncertainty_components"],
            ["measurement_noise", "between_transition_variation"],
        )
        self.assertLessEqual(decomposed["mean_interactions"], 3)
        self.assertGreaterEqual(decomposed["mean_false_stop_interaction_cost"], 0.0)

    def test_report_does_not_leak_simulator_truth_and_is_reproducible(self):
        first = evaluate_predictor_comparison(seeds=(101, 202))
        second = evaluate_predictor_comparison(seeds=(101, 202))
        self.assertEqual(first, second)
        payload = json.dumps(first, sort_keys=True)
        for hidden_key in ("raw_effect", "processed_effect", "processing_cost",
                           "filterable-resource", "true_type"):
            self.assertNotIn(hidden_key, payload)


if __name__ == "__main__":
    unittest.main()
