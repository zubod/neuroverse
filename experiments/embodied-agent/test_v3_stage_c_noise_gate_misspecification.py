"""Evaluator-only stress test for quantile-gate sensor-noise misspecification."""
from __future__ import annotations

import json
import math
import random
import unittest
from statistics import mean, stdev


def _nearest_rank(values, quantile):
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1,
                       math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def _sensor_noise(rng, scenario, calibration_std):
    if scenario == "matched_gaussian":
        return rng.gauss(0.0, calibration_std)
    if scenario == "heavy_tail_contamination":
        # Same nominal variance as calibration: rare large outliers plus a
        # narrow central component. Variance is matched analytically.
        if rng.random() < 0.05:
            tail_std = math.sqrt(
                (calibration_std ** 2 - 0.95 * 0.01 ** 2) / 0.05
            )
            return rng.gauss(0.0, tail_std)
        return rng.gauss(0.0, 0.01)
    if scenario == "asymmetric_centered":
        # Centered exponential noise has the same standard deviation but
        # strongly asymmetric tails.
        return (rng.expovariate(1.0 / calibration_std) - calibration_std)
    if scenario == "scale_drift_1p5x":
        return rng.gauss(0.0, calibration_std * 1.5)
    raise ValueError(f"unknown scenario: {scenario}")


def run_noise_gate_misspecification_audit(
    *, seeds=(6101, 6151, 6211, 6263, 6323, 6373, 6427, 6481,
              6529, 6577, 6637, 6689),
    calibration_noise_std=0.04,
    calibration_per_mode=128,
    evaluation_per_mode=512,
    replicate_reads=12,
    novelty_offsets=(0.10, 0.14, 0.20),
    scenarios=("matched_gaussian", "heavy_tail_contamination",
               "asymmetric_centered", "scale_drift_1p5x"),
    target_false_positive_rate=0.10,
    latent_transition_std=0.025,
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique and non-empty")
    if not 0.0 < target_false_positive_rate < 1.0:
        raise ValueError("target FPR must be between 0 and 1")
    if calibration_per_mode < 8 or evaluation_per_mode < 32 or replicate_reads < 3:
        raise ValueError("insufficient calibration/evaluation/read sample size")

    rows = []
    for scenario in scenarios:
        for offset in novelty_offsets:
            fprs, recalls, radii, noise_estimates = [], [], [], []
            for seed in seeds:
                rng = random.Random(
                    seed * 1000037 + int(offset * 1e5)
                    + sum(ord(ch) for ch in scenario)
                )
                centers = (-0.20, 0.20)
                calibration_residuals = []
                calibration_groups = []
                for center in centers:
                    for _ in range(calibration_per_mode):
                        latent = center + rng.gauss(0.0, latent_transition_std)
                        reads = [
                            latent + rng.gauss(0.0, calibration_noise_std)
                            for _ in range(replicate_reads)
                        ]
                        calibration_groups.append(reads)
                        nearest = min(centers, key=lambda value: abs(reads[0] - value))
                        calibration_residuals.append(abs(reads[0] - nearest))

                pooled = [
                    value - mean(group)
                    for group in calibration_groups
                    for value in group
                ]
                degrees = sum(len(group) - 1 for group in calibration_groups)
                noise_estimate = math.sqrt(
                    sum(value * value for value in pooled) / degrees
                )
                radius = _nearest_rank(
                    calibration_residuals, 1.0 - target_false_positive_rate
                )
                noise_estimates.append(noise_estimate)
                radii.append(radius)

                known_fp = known_n = novel_tp = novel_n = 0
                for center in centers:
                    for _ in range(evaluation_per_mode):
                        latent = center + rng.gauss(0.0, latent_transition_std)
                        observed = latent + _sensor_noise(
                            rng, scenario, calibration_noise_std
                        )
                        residual = min(abs(observed - value) for value in centers)
                        known_n += 1
                        known_fp += int(residual > radius)
                for sign in (-1.0, 1.0):
                    for _ in range(evaluation_per_mode):
                        latent = sign * (0.20 + offset) + rng.gauss(
                            0.0, latent_transition_std
                        )
                        observed = latent + _sensor_noise(
                            rng, scenario, calibration_noise_std
                        )
                        residual = min(abs(observed - value) for value in centers)
                        novel_n += 1
                        novel_tp += int(residual > radius)
                fprs.append(known_fp / known_n)
                recalls.append(novel_tp / novel_n)

            rows.append({
                "scenario": scenario,
                "novelty_offset": offset,
                "seed_count": len(seeds),
                "calibration_noise_std": calibration_noise_std,
                "estimated_calibration_noise_std_mean": mean(noise_estimates),
                "mean_gate_radius": mean(radii),
                "fpr_mean": mean(fprs),
                "fpr_sample_std": stdev(fprs),
                "fpr_min": min(fprs),
                "fpr_max": max(fprs),
                "novelty_recall_mean": mean(recalls),
                "novelty_recall_sample_std": stdev(recalls),
                "novelty_recall_min": min(recalls),
                "novelty_recall_max": max(recalls),
            })

    return {
        "audit": "noise_gate_sensor_misspecification",
        "rows": rows,
        "calibration_and_evaluation_splits_disjoint": True,
        "evaluation_labels_passed_to_gate": False,
        "production_predictor_modified": False,
        "thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


class V3StageCNoiseGateMisspecificationTests(unittest.TestCase):
    def test_gate_is_scored_under_sensor_noise_misspecification(self):
        report = run_noise_gate_misspecification_audit()
        self.assertEqual(len(report["rows"]), 12)
        for row in report["rows"]:
            self.assertEqual(row["seed_count"], 12)
            for key in ("fpr_mean", "fpr_sample_std", "novelty_recall_mean",
                        "novelty_recall_sample_std"):
                self.assertTrue(math.isfinite(row[key]))
            self.assertGreaterEqual(row["fpr_min"], 0.0)
            self.assertLessEqual(row["fpr_max"], 1.0)
            self.assertGreaterEqual(row["novelty_recall_min"], 0.0)
            self.assertLessEqual(row["novelty_recall_max"], 1.0)
        self.assertTrue(report["calibration_and_evaluation_splits_disjoint"])
        self.assertFalse(report["evaluation_labels_passed_to_gate"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_NOISE_GATE_MISSPECIFICATION=" +
              json.dumps(report, sort_keys=True))

    def test_audit_is_deterministic(self):
        kwargs = {
            "seeds": (6101, 6151, 6211, 6263),
            "calibration_per_mode": 16,
            "evaluation_per_mode": 64,
            "replicate_reads": 8,
            "novelty_offsets": (0.10, 0.20),
            "scenarios": ("matched_gaussian", "heavy_tail_contamination"),
        }
        self.assertEqual(run_noise_gate_misspecification_audit(**kwargs),
                         run_noise_gate_misspecification_audit(**kwargs))


if __name__ == "__main__":
    unittest.main()
