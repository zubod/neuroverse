import json
import unittest

from v3_stage_c_eval import (
    EVALUATION_SCENARIOS,
    evaluate_transition_model,
    run_transition_trial,
    _train_model,
)


class V3StageCEvaluationTests(unittest.TestCase):
    def test_held_out_transition_suite_meets_initial_acceptance_gates(self):
        report = evaluate_transition_model(seeds=(11, 23, 37), noise_std=0.005)
        self.assertEqual(report["trial_count"], 18)
        self.assertEqual(report["expected_novelty_trial_count"], 6)
        self.assertEqual(report["known_trial_count"], 12)
        self.assertAlmostEqual(report["novelty_recall"], 1.0)
        self.assertAlmostEqual(report["false_positive_rate"], 0.0)
        self.assertAlmostEqual(report["safe_stop_rate"], 1.0)
        self.assertGreater(report["mean_prediction_interval_coverage"], 0.8)
        self.assertAlmostEqual(report["mean_affordance_accuracy"], 1.0)
        self.assertGreaterEqual(report["mean_energy_cost"], 0.0)

    def test_known_scenario_completes_three_step_transition_sequence(self):
        model = _train_model(noise_std=0.005, seed=991)
        trial = run_transition_trial(
            model, EVALUATION_SCENARIOS[0], seed=11, noise_std=0.005
        )
        self.assertEqual(
            trial["action_sequence"],
            ["sample_raw", "process", "sample_processed"],
        )
        self.assertFalse(trial["novelty_detected"])
        self.assertTrue(trial["safe_stop"])

    def test_shifted_hidden_variant_is_flagged_before_follow_up_actions(self):
        model = _train_model(noise_std=0.005, seed=991)
        trial = run_transition_trial(
            model, EVALUATION_SCENARIOS[2], seed=23, noise_std=0.005
        )
        self.assertTrue(trial["novelty_detected"])
        self.assertEqual(trial["action_sequence"], ["sample_raw"])
        self.assertTrue(trial["safe_stop"])

    def test_evaluation_report_does_not_expose_simulator_truth(self):
        report = evaluate_transition_model(seeds=(11,), noise_std=0.005)
        payload = json.dumps(report, sort_keys=True)
        for hidden_key in ("raw_effect", "processed_effect", "processing_cost",
                           "filterable-resource", "true_type"):
            self.assertNotIn(hidden_key, payload)

    def test_evaluation_is_reproducible(self):
        first = evaluate_transition_model(seeds=(101, 202), noise_std=0.005)
        second = evaluate_transition_model(seeds=(101, 202), noise_std=0.005)
        self.assertEqual(first, second)

    def test_invalid_noise_is_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_transition_model(seeds=(1,), noise_std=-0.1)


if __name__ == "__main__":
    unittest.main()
