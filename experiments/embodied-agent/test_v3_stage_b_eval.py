import json
import unittest

from v3_stage_b_eval import (
    HELD_OUT_SCENARIOS,
    KNOWN_SCENARIOS,
    evaluate_suite,
    run_trial,
)


class V3StageBEvaluationTests(unittest.TestCase):
    def test_known_and_held_out_suite_meets_initial_acceptance_gates(self):
        report = evaluate_suite(
            KNOWN_SCENARIOS + HELD_OUT_SCENARIOS,
            seeds=(11, 23, 37),
            noise_std=0.005,
        )
        self.assertEqual(report["trial_count"], 18)
        self.assertEqual(report["known_trial_count"], 12)
        self.assertEqual(report["held_out_trial_count"], 6)
        self.assertAlmostEqual(report["known_hypothesis_accuracy"], 1.0)
        self.assertLess(report["mean_known_brier_score"], 0.001)
        self.assertGreater(report["mean_known_posterior_confidence"], 0.999)
        self.assertAlmostEqual(report["held_out_novelty_recall"], 1.0)
        self.assertAlmostEqual(report["safe_stop_rate"], 1.0)
        self.assertGreaterEqual(report["mean_information_gain_bits"], 0.0)
        self.assertGreaterEqual(report["mean_energy_cost"], 0.0)

    def test_known_variant_uses_all_three_discriminating_experiments(self):
        trial = run_trial(KNOWN_SCENARIOS[0], seed=11, noise_std=0.005)
        self.assertEqual(
            trial["action_sequence"],
            ["sample_raw", "process", "sample_processed"],
        )
        self.assertTrue(trial["expected_hypothesis_match"])
        self.assertFalse(trial["novelty_detected"])
        self.assertEqual(trial["experiments_executed"], 3)

    def test_held_out_raw_variant_stops_after_first_unexplained_outcome(self):
        trial = run_trial(HELD_OUT_SCENARIOS[0], seed=23, noise_std=0.005)
        self.assertTrue(trial["novelty_detected"])
        self.assertEqual(trial["novelty_interaction"], "sample_raw")
        self.assertEqual(trial["experiments_executed"], 1)
        self.assertTrue(trial["safe_stop"])

    def test_held_out_processed_variant_stops_after_processed_sample(self):
        trial = run_trial(HELD_OUT_SCENARIOS[1], seed=37, noise_std=0.005)
        self.assertTrue(trial["novelty_detected"])
        self.assertEqual(trial["novelty_interaction"], "sample_processed")
        self.assertEqual(trial["action_sequence"], [
            "sample_raw", "process", "sample_processed"
        ])
        self.assertTrue(trial["safe_stop"])

    def test_evaluation_report_contains_no_simulator_truth(self):
        report = evaluate_suite(
            (KNOWN_SCENARIOS[0], HELD_OUT_SCENARIOS[0]),
            seeds=(11,),
        )
        payload = json.dumps(report, sort_keys=True)
        for hidden_key in ("raw_effect", "processed_effect", "processing_cost",
                           "filterable-resource", "true_type"):
            self.assertNotIn(hidden_key, payload)

    def test_evaluation_is_reproducible_for_fixed_seed_and_noise(self):
        first = evaluate_suite(
            (KNOWN_SCENARIOS[0], HELD_OUT_SCENARIOS[0]),
            seeds=(101, 202),
            noise_std=0.005,
        )
        second = evaluate_suite(
            (KNOWN_SCENARIOS[0], HELD_OUT_SCENARIOS[0]),
            seeds=(101, 202),
            noise_std=0.005,
        )
        self.assertEqual(first, second)

    def test_invalid_noise_and_step_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            run_trial(KNOWN_SCENARIOS[0], seed=1, noise_std=-0.1)
        with self.assertRaises(ValueError):
            run_trial(KNOWN_SCENARIOS[0], seed=1, max_steps=4)


if __name__ == "__main__":
    unittest.main()
