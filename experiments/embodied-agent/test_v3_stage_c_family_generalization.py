"""Independent-family and held-out-combination checks for Stage C."""
import json
import unittest

from v3_stage_c_comparison import evaluate_family_generalization


class StageCFamilyGeneralizationTests(unittest.TestCase):
    def test_family_split_and_equal_interaction_budget(self):
        report = evaluate_family_generalization(
            noise_levels=(0.005, 0.02, 0.04),
            training_noise_std=0.005,
            seeds=(11, 23, 37),
        )
        self.assertEqual(report["training_family_count"], 2)
        self.assertEqual(report["evaluation_family_count"], 3)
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
                for family in metrics["families"].values():
                    self.assertEqual(family["trial_count"], 9)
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


if __name__ == "__main__":
    unittest.main()
