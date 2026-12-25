import json
import unittest

from v3_stage_c_comparison import evaluate_noise_sweep


class V3StageCNoiseSweepTests(unittest.TestCase):
    def test_noise_sweep_covers_all_methods_and_fixed_budgets(self):
        report = evaluate_noise_sweep()
        self.assertEqual(report["trial_count_per_method_per_noise"], 30)
        self.assertEqual(report["interaction_budget"], 3)
        print("STAGE_C_NOISE_SWEEP=" + json.dumps(report["results"], sort_keys=True))
        self.assertEqual(report["bayesian_measurement_sigma"], 0.01)
        self.assertEqual(report["bayesian_novelty_threshold"], 0.025)
        self.assertEqual(report["noise_levels"], [0.0025, 0.005, 0.01, 0.02, 0.04])
        for level in ("0.0025", "0.005", "0.01", "0.02", "0.04"):
            for metrics in report["results"][level].values():
                self.assertEqual(metrics["trial_count"], 30)
                self.assertLessEqual(metrics["mean_interactions"], 3)
                self.assertGreaterEqual(metrics["mean_false_stop_interaction_cost"], 0.0)

    def test_fixed_training_noise_sweep_exposes_noise_shift(self):
        report = evaluate_noise_sweep(
            noise_levels=(0.005, 0.02, 0.04),
            seeds=(11, 23, 37, 53, 71),
            training_noise_std=0.005,
        )
        self.assertEqual(report["training_noise_mode"], "fixed")
        self.assertEqual(report["training_noise_std"], 0.005)
        print("STAGE_C_NOISE_SHIFT=" + json.dumps(report["results"], sort_keys=True))
        for level in ("0.005", "0.02", "0.04"):
            for metrics in report["results"][level].values():
                self.assertEqual(metrics["trial_count"], 30)
                self.assertLessEqual(metrics["mean_interactions"], 3)
                self.assertGreaterEqual(metrics["mean_false_stop_interaction_cost"], 0.0)

    def test_online_model_preserves_baseline_gate_at_reference_noise(self):
        report = evaluate_noise_sweep(
            noise_levels=(0.005,),
            seeds=(11, 23, 37),
        )
        online = report["results"]["0.005"]["online_transition"]
        self.assertAlmostEqual(online["novelty_recall"], 1.0)
        self.assertAlmostEqual(online["false_positive_rate"], 0.0)
        self.assertAlmostEqual(online["mean_false_stop_interaction_cost"], 0.0)
        self.assertAlmostEqual(online["affordance_accuracy"], 1.0)

    def test_sweep_is_reproducible_and_does_not_leak_hidden_truth(self):
        first = evaluate_noise_sweep(noise_levels=(0.005, 0.02), seeds=(101, 202))
        second = evaluate_noise_sweep(noise_levels=(0.005, 0.02), seeds=(101, 202))
        self.assertEqual(first, second)
        payload = json.dumps(first, sort_keys=True)
        for hidden_key in ("raw_effect", "processed_effect", "processing_cost",
                           "filterable-resource", "true_type"):
            self.assertNotIn(hidden_key, payload)

    def test_invalid_noise_levels_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_noise_sweep(noise_levels=())
        with self.assertRaises(ValueError):
            evaluate_noise_sweep(noise_levels=(0.005, -0.01))
        with self.assertRaises(ValueError):
            evaluate_noise_sweep(noise_levels=(0.005, 0.005))
        with self.assertRaises(ValueError):
            evaluate_noise_sweep(noise_levels=(0.005,), training_noise_std=-0.01)
        with self.assertRaises(ValueError):
            evaluate_noise_sweep(noise_levels=(0.005,), training_noise_std=True)


if __name__ == "__main__":
    unittest.main()
