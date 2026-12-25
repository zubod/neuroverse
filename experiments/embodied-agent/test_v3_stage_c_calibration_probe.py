import json
import unittest

from v3_stage_c_calibration_probe import (
    estimate_variance_components,
    run_calibration_probe,
)


class V3StageCCalibrationProbeTests(unittest.TestCase):
    def test_repeated_readings_separate_measurement_from_transition_variance(self):
        groups = (
            (0.19, 0.20, 0.21, 0.20),
            (-0.21, -0.20, -0.19, -0.20),
            (0.20, 0.19, 0.21, 0.20),
            (-0.20, -0.21, -0.19, -0.20),
        )
        result = estimate_variance_components(groups)
        self.assertGreater(result["measurement_variance"], 0.0)
        self.assertGreater(result["between_transition_variance"], 0.0)
        self.assertGreater(result["pooled_variance"], result["measurement_variance"])
        self.assertAlmostEqual(
            result["predictive_variance"],
            result["measurement_variance"] + result["between_transition_variance"],
        )

    def test_single_underlying_transition_replicates_estimate_only_sensor_noise(self):
        groups = (
            (0.19, 0.20, 0.21, 0.20),
            (0.20, 0.19, 0.21, 0.20),
            (0.21, 0.20, 0.19, 0.20),
        )
        result = estimate_variance_components(groups)
        self.assertGreater(result["measurement_variance"], 0.0)
        self.assertEqual(result["between_transition_variance"], 0.0)

    def test_probe_recovers_noise_and_separates_h1_h2_variation(self):
        report = run_calibration_probe(
            noise_levels=(0.005, 0.02),
            transitions_per_mechanic=40,
            repeats_per_transition=12,
            seed=1234,
        )
        self.assertFalse(report["hidden_mechanic_labels_used_by_estimator"])
        self.assertFalse(report["world_actions_repeated_for_sensor_replicates"])
        self.assertAlmostEqual(report["true_between_mechanic_std"], 0.20)
        print("STAGE_C_CALIBRATION_METRICS=" + json.dumps(report, sort_keys=True))
        for item in report["noise_sweep"]:
            self.assertAlmostEqual(
                item["measurement_std"], item["true_measurement_std"], delta=0.002
            )
            self.assertAlmostEqual(
                item["between_transition_std"],
                item["true_between_mechanic_std"],
                delta=0.01,
            )
            self.assertGreater(item["pooled_std"], item["measurement_std"])

    def test_probe_tracks_noise_shift_without_repeating_world_actions(self):
        report = run_calibration_probe(
            noise_levels=(0.005,),
            transitions_per_mechanic=40,
            repeats_per_transition=12,
            seed=77,
            shift_from=0.005,
            shift_to=0.02,
        )
        before = report["noise_shift"]["estimates"]["before"]
        after = report["noise_shift"]["estimates"]["after"]
        self.assertAlmostEqual(before["measurement_std"], 0.005, delta=0.002)
        self.assertAlmostEqual(after["measurement_std"], 0.02, delta=0.004)
        self.assertFalse(report["predictor_modified"])
        self.assertFalse(report["training_performed"])
        self.assertEqual(report["optimizer_steps"], 0)
        self.assertFalse(report["checkpoint_modified"])

    def test_probe_is_deterministic_and_does_not_serialize_hidden_labels(self):
        first = run_calibration_probe(noise_levels=(0.005, 0.02), seed=909)
        second = run_calibration_probe(noise_levels=(0.005, 0.02), seed=909)
        self.assertEqual(first, second)
        payload = json.dumps(first, sort_keys=True)
        self.assertNotIn('"H1"', payload)
        self.assertNotIn('"H2"', payload)
        self.assertNotIn("raw_effect", payload)
        self.assertNotIn("processed_effect", payload)

    def test_invalid_or_unbalanced_groups_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least two transitions"):
            estimate_variance_components(((0.1, 0.2),))
        with self.assertRaisesRegex(ValueError, "at least two independent readings"):
            estimate_variance_components(((0.1,), (0.2,)))
        with self.assertRaisesRegex(ValueError, "balanced"):
            estimate_variance_components(((0.1, 0.2), (0.2, 0.3, 0.4)))


if __name__ == "__main__":
    unittest.main()
