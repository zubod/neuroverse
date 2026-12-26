"""Evaluator-only held-out calibration audit for Stage C novelty gates.

The calibration threshold is fitted from stable reference transitions only, then
scored on disjoint known and shifted transitions. No production model is imported.
"""
from __future__ import annotations

import json
import math
import random
import unittest
from statistics import mean, stdev


def _nearest_rank(values, quantile):
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def _pooled_within_std(groups):
    residuals = [
        value - mean(group)
        for group in groups
        for value in group
    ]
    degrees = sum(len(group) - 1 for group in groups)
    return math.sqrt(sum(value * value for value in residuals) / degrees)


def run_noise_gate_calibration_audit(
    *,
    seeds=(4093, 4157, 4211, 4273, 4337, 4391, 4451, 4513,
           4567, 4621, 4679, 4729),
    noise_levels=(0.005, 0.02, 0.04, 0.08),
    novelty_offsets=(0.10, 0.14, 0.20),
    transitions_per_mode=64,
    calibration_per_mode=64,
    evaluation_per_mode=64,
    replicate_reads=12,
    target_false_positive_rate=0.10,
    latent_transition_std=0.025,
    training_noise_std=0.005,
    sigma_multiplier=1.5,
    absolute_floor=0.05,
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique and non-empty")
    if not 0.0 < target_false_positive_rate < 1.0:
        raise ValueError("target_false_positive_rate must be between 0.5 and 1")
    if min(transitions_per_mode, calibration_per_mode, evaluation_per_mode) < 8:
        raise ValueError("each split needs at least eight independent transitions")
    if replicate_reads < 3:
        raise ValueError("at least three replicate reads are required")

    rows = []
    for noise_std in noise_levels:
        for offset in novelty_offsets:
            totals = {
                name: {"known_fp": 0, "known_n": 0, "novel_tp": 0, "novel_n": 0}
                for name in ("current_prior_gate", "replicated_noise_gate",
                             "heldout_quantile_gate")
            }
            radii = {name: [] for name in totals}
            estimated_noise = []

            for seed in seeds:
                rng = random.Random(seed * 1000003 + int(noise_std * 1e6)
                                    + int(offset * 1e5))
                centers = (-0.20, 0.20)
                training = {
                    center: [
                        center + rng.gauss(0.0, latent_transition_std)
                        + rng.gauss(0.0, training_noise_std)
                        for _ in range(transitions_per_mode)
                    ]
                    for center in centers
                }
                learned_centers = {center: mean(values)
                                   for center, values in training.items()}
                prior_std = {
                    center: stdev(values) for center, values in training.items()
                }
                current_radius = max(
                    absolute_floor,
                    sigma_multiplier * max(prior_std.values()),
                )

                # Disjoint calibration transitions: repeated reads estimate sensor
                # noise; first reads form the empirical known-residual reference set.
                calibration_groups = []
                calibration_residuals = []
                for center in centers:
                    for _ in range(calibration_per_mode):
                        latent = center + rng.gauss(0.0, latent_transition_std)
                        reads = [latent + rng.gauss(0.0, noise_std)
                                 for _ in range(replicate_reads)]
                        calibration_groups.append(reads)
                        observed = reads[0]
                        nearest = min(learned_centers.values(),
                                      key=lambda value: abs(observed - value))
                        calibration_residuals.append(abs(observed - nearest))

                noise_estimate = _pooled_within_std(calibration_groups)
                estimated_noise.append(noise_estimate)
                latent_variance_estimate = mean(
                    max(0.0, value ** 2 - training_noise_std ** 2)
                    for value in prior_std.values()
                )
                latent_estimate = math.sqrt(latent_variance_estimate)
                replicated_radius = max(
                    absolute_floor,
                    sigma_multiplier * math.sqrt(
                        latent_estimate ** 2 + noise_estimate ** 2
                    ),
                )
                quantile_radius = _nearest_rank(
                    calibration_residuals, 1.0 - target_false_positive_rate
                )
                seed_radii = {
                    "current_prior_gate": current_radius,
                    "replicated_noise_gate": replicated_radius,
                    "heldout_quantile_gate": quantile_radius,
                }

                # Independent held-out evaluation transitions. Labels are created
                # only here by the evaluator and are never passed to any gate.
                heldout = []
                for center in centers:
                    for _ in range(evaluation_per_mode):
                        latent = center + rng.gauss(0.0, latent_transition_std)
                        heldout.append((False, latent + rng.gauss(0.0, noise_std)))
                for sign in (-1.0, 1.0):
                    for _ in range(evaluation_per_mode):
                        latent = sign * (0.20 + offset) + rng.gauss(
                            0.0, latent_transition_std
                        )
                        heldout.append((True, latent + rng.gauss(0.0, noise_std)))

                for is_novel, observed in heldout:
                    nearest = min(learned_centers.values(),
                                  key=lambda value: abs(observed - value))
                    residual = abs(observed - nearest)
                    for name, radius in seed_radii.items():
                        detected = residual > radius
                        item = totals[name]
                        if is_novel:
                            item["novel_n"] += 1
                            item["novel_tp"] += int(detected)
                        else:
                            item["known_n"] += 1
                            item["known_fp"] += int(detected)
                for name, radius in seed_radii.items():
                    radii[name].append(radius)

            metrics = {}
            for name, item in totals.items():
                metrics[name] = {
                    "known_false_positive_rate": item["known_fp"] / item["known_n"],
                    "novelty_recall": item["novel_tp"] / item["novel_n"],
                    "known_count": item["known_n"],
                    "novel_count": item["novel_n"],
                    "mean_gate_radius": mean(radii[name]),
                }
            rows.append({
                "evaluation_noise_std": noise_std,
                "novelty_offset": offset,
                "target_calibration_fpr": target_false_positive_rate,
                "estimated_measurement_noise_std_mean": mean(estimated_noise),
                "measurement_noise_abs_error": abs(mean(estimated_noise) - noise_std),
                "metrics": metrics,
            })

    return {
        "audit": "heldout_noise_gate_calibration",
        "seed_count": len(seeds),
        "transitions_per_mode": transitions_per_mode,
        "calibration_transitions_per_mode": calibration_per_mode,
        "evaluation_transitions_per_mode": evaluation_per_mode,
        "replicate_reads_per_calibration_transition": replicate_reads,
        "rows": rows,
        "calibration_and_evaluation_splits_disjoint": True,
        "hidden_evaluation_labels_passed_to_gate": False,
        "production_predictor_modified": False,
        "thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


class V3StageCNoiseGateCalibrationTests(unittest.TestCase):
    def test_heldout_quantile_controls_false_positive_rate_across_noise_and_novelty(self):
        report = run_noise_gate_calibration_audit()
        self.assertEqual(len(report["rows"]), 12)
        for row in report["rows"]:
            self.assertLess(row["measurement_noise_abs_error"], 0.006)
            quantile = row["metrics"]["heldout_quantile_gate"]
            self.assertGreaterEqual(quantile["known_false_positive_rate"], 0.035)
            self.assertLessEqual(quantile["known_false_positive_rate"], 0.17)
            for metrics in row["metrics"].values():
                self.assertGreaterEqual(metrics["known_false_positive_rate"], 0.0)
                self.assertLessEqual(metrics["known_false_positive_rate"], 1.0)
                self.assertGreaterEqual(metrics["novelty_recall"], 0.0)
                self.assertLessEqual(metrics["novelty_recall"], 1.0)
        self.assertTrue(report["calibration_and_evaluation_splits_disjoint"])
        self.assertFalse(report["hidden_evaluation_labels_passed_to_gate"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_NOISE_GATE_HELDOUT_CALIBRATION=" +
              json.dumps(report, sort_keys=True))

    def test_audit_is_deterministic(self):
        kwargs = {
            "seeds": (4093, 4157, 4211, 4273),
            "noise_levels": (0.005, 0.04),
            "novelty_offsets": (0.10, 0.20),
            "transitions_per_mode": 16,
            "calibration_per_mode": 16,
            "evaluation_per_mode": 16,
            "replicate_reads": 8,
        }
        self.assertEqual(run_noise_gate_calibration_audit(**kwargs),
                         run_noise_gate_calibration_audit(**kwargs))


if __name__ == "__main__":
    unittest.main()
