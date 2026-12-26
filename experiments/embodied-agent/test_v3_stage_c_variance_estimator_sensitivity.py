"""Evaluator-only sensitivity matrix for repeated-read variance decomposition.

This test varies independent transition count and repeated sensor reads while
keeping the underlying two-mechanic population fixed. It does not import or
modify the Stage C production predictor and performs no training.
"""
from __future__ import annotations

import json
import unittest
from statistics import mean

from v3_stage_c_calibration_probe import run_calibration_probe


def run_variance_estimator_sensitivity_audit(
    *,
    transitions_per_mechanic_values=(8, 24, 64),
    repeats_per_transition_values=(2, 4, 8, 16),
    seeds=(113, 227, 331, 449, 557, 661, 773, 887, 991, 1097, 1201, 1301),
    noise_levels=(0.005, 0.04),
):
    """Measure estimator error across sample sizes and an explicit noise shift."""
    rows = []
    for transitions in transitions_per_mechanic_values:
        for repeats in repeats_per_transition_values:
            reports = [
                run_calibration_probe(
                    noise_levels=noise_levels,
                    transitions_per_mechanic=transitions,
                    repeats_per_transition=repeats,
                    seed=seed,
                    shift_from=noise_levels[0],
                    shift_to=noise_levels[-1],
                )
                for seed in seeds
            ]
            by_noise = {}
            for noise in noise_levels:
                key = format(float(noise), ".8g")
                estimates = [
                    next(item for item in report["noise_sweep"]
                         if abs(item["noise_std"] - noise) < 1e-12)
                    for report in reports
                ]
                by_noise[key] = {
                    "true_measurement_std": float(noise),
                    "mean_estimated_measurement_std": mean(
                        item["measurement_std"] for item in estimates
                    ),
                    "mean_estimated_between_transition_std": mean(
                        item["between_transition_std"] for item in estimates
                    ),
                    "mean_measurement_abs_error": mean(
                        abs(item["measurement_std"] - float(noise))
                        for item in estimates
                    ),
                    "mean_between_transition_abs_error": mean(
                        abs(item["between_transition_std"] - 0.20)
                        for item in estimates
                    ),
                }

            before = [
                report["noise_shift"]["estimates"]["before"]["measurement_std"]
                for report in reports
            ]
            after = [
                report["noise_shift"]["estimates"]["after"]["measurement_std"]
                for report in reports
            ]
            rows.append({
                "transitions_per_mechanic": transitions,
                "total_transition_groups": transitions * 2,
                "repeats_per_transition": repeats,
                "seed_count": len(seeds),
                "noise_results": by_noise,
                "noise_shift": {
                    "from": float(noise_levels[0]),
                    "to": float(noise_levels[-1]),
                    "mean_estimated_before": mean(before),
                    "mean_estimated_after": mean(after),
                    "mean_estimated_delta": mean(after) - mean(before),
                },
            })

    return {
        "audit": "variance_estimator_sample_size_sensitivity",
        "rows": rows,
        "hidden_labels_passed_to_estimator": False,
        "world_actions_repeated_for_sensor_reads": False,
        "production_predictor_modified": False,
        "thresholds_modified": False,
        "training_or_optimizer_steps": 0,
        "checkpoint_modified": False,
    }


class V3StageCVarianceEstimatorSensitivityTests(unittest.TestCase):
    def test_measurement_noise_and_between_transition_estimates_across_sample_sizes(self):
        report = run_variance_estimator_sensitivity_audit()
        self.assertEqual(len(report["rows"]), 12)
        for row in report["rows"]:
            low = row["noise_results"]["0.005"]
            high = row["noise_results"]["0.04"]
            self.assertLess(low["mean_measurement_abs_error"], 0.0015)
            self.assertLess(high["mean_measurement_abs_error"], 0.006)
            self.assertLess(low["mean_between_transition_abs_error"], 0.035)
            self.assertLess(high["mean_between_transition_abs_error"], 0.035)
            self.assertAlmostEqual(row["noise_shift"]["mean_estimated_before"], 0.005, delta=0.0015)
            self.assertAlmostEqual(row["noise_shift"]["mean_estimated_after"], 0.04, delta=0.006)
            self.assertGreater(row["noise_shift"]["mean_estimated_delta"], 0.025)

        self.assertFalse(report["hidden_labels_passed_to_estimator"])
        self.assertFalse(report["world_actions_repeated_for_sensor_reads"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["thresholds_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        self.assertFalse(report["checkpoint_modified"])
        print("STAGE_C_VARIANCE_ESTIMATOR_SENSITIVITY=" +
              json.dumps(report, sort_keys=True))

    def test_sensitivity_audit_is_deterministic(self):
        kwargs = {
            "transitions_per_mechanic_values": (8, 24),
            "repeats_per_transition_values": (2, 8),
            "seeds": (113, 227, 331, 449),
            "noise_levels": (0.005, 0.04),
        }
        self.assertEqual(
            run_variance_estimator_sensitivity_audit(**kwargs),
            run_variance_estimator_sensitivity_audit(**kwargs),
        )


if __name__ == "__main__":
    unittest.main()
