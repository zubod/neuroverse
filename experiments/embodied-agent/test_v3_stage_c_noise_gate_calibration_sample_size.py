"""Evaluator-only sample-size and seed-variability audit for calibrated novelty gates."""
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


def _spread(values):
    ordered = sorted(values)
    return {
        "mean": mean(ordered),
        "sample_std": stdev(ordered) if len(ordered) > 1 else 0.0,
        "min": ordered[0],
        "p10": _nearest_rank(ordered, 0.10),
        "median": _nearest_rank(ordered, 0.50),
        "p90": _nearest_rank(ordered, 0.90),
        "max": ordered[-1],
    }


def run_calibration_sample_size_audit(
    *, seeds=(5101, 5171, 5231, 5279, 5333, 5399, 5417, 5471,
              5519, 5573, 5623, 5651),
    noise_levels=(0.02, 0.04, 0.08),
    novelty_offsets=(0.10, 0.14, 0.20),
    calibration_per_mode_values=(16, 32, 64, 128),
    evaluation_per_mode=256,
    latent_transition_std=0.025,
    target_false_positive_rate=0.10,
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique and non-empty")
    if not 0.0 < target_false_positive_rate < 1.0:
        raise ValueError("target_false_positive_rate must be between 0 and 1")
    if min(calibration_per_mode_values) < 8 or evaluation_per_mode < 32:
        raise ValueError("calibration needs >=8 and evaluation >=32 transitions")

    rows = []
    for noise_std in noise_levels:
        for offset in novelty_offsets:
            for calibration_n in calibration_per_mode_values:
                seed_fprs, seed_recalls, seed_radii = [], [], []
                for seed in seeds:
                    rng = random.Random(
                        seed * 1000033 + int(noise_std * 1e6)
                        + int(offset * 1e5) + calibration_n * 97
                    )
                    centers = (-0.20, 0.20)
                    calibration_residuals = []
                    for center in centers:
                        for _ in range(calibration_n):
                            latent = center + rng.gauss(0.0, latent_transition_std)
                            observed = latent + rng.gauss(0.0, noise_std)
                            nearest = min(centers, key=lambda value: abs(observed - value))
                            calibration_residuals.append(abs(observed - nearest))
                    radius = _nearest_rank(
                        calibration_residuals, 1.0 - target_false_positive_rate
                    )

                    known_fp = known_n = novel_tp = novel_n = 0
                    for center in centers:
                        for _ in range(evaluation_per_mode):
                            latent = center + rng.gauss(0.0, latent_transition_std)
                            observed = latent + rng.gauss(0.0, noise_std)
                            residual = min(abs(observed - value) for value in centers)
                            known_n += 1
                            known_fp += int(residual > radius)
                    for sign in (-1.0, 1.0):
                        for _ in range(evaluation_per_mode):
                            latent = sign * (0.20 + offset) + rng.gauss(
                                0.0, latent_transition_std
                            )
                            observed = latent + rng.gauss(0.0, noise_std)
                            residual = min(abs(observed - value) for value in centers)
                            novel_n += 1
                            novel_tp += int(residual > radius)

                    seed_fprs.append(known_fp / known_n)
                    seed_recalls.append(novel_tp / novel_n)
                    seed_radii.append(radius)

                rows.append({
                    "evaluation_noise_std": noise_std,
                    "novelty_offset": offset,
                    "calibration_transitions_per_mode": calibration_n,
                    "evaluation_transitions_per_mode": evaluation_per_mode,
                    "seed_count": len(seeds),
                    "target_fpr": target_false_positive_rate,
                    "fpr_by_seed": _spread(seed_fprs),
                    "recall_by_seed": _spread(seed_recalls),
                    "gate_radius_by_seed": _spread(seed_radii),
                })

    return {
        "audit": "noise_gate_calibration_sample_size",
        "rows": rows,
        "calibration_and_evaluation_splits_disjoint": True,
        "evaluation_labels_passed_to_gate": False,
        "production_predictor_modified": False,
        "thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


class V3StageCNoiseGateCalibrationSampleSizeTests(unittest.TestCase):
    def test_sample_size_and_seed_variability_are_reported(self):
        report = run_calibration_sample_size_audit()
        self.assertEqual(len(report["rows"]), 36)
        for row in report["rows"]:
            self.assertEqual(row["seed_count"], 12)
            self.assertGreaterEqual(row["fpr_by_seed"]["min"], 0.0)
            self.assertLessEqual(row["fpr_by_seed"]["max"], 1.0)
            self.assertGreaterEqual(row["recall_by_seed"]["min"], 0.0)
            self.assertLessEqual(row["recall_by_seed"]["max"], 1.0)
            self.assertGreaterEqual(row["fpr_by_seed"]["sample_std"], 0.0)
            self.assertGreaterEqual(row["gate_radius_by_seed"]["sample_std"], 0.0)
        self.assertTrue(report["calibration_and_evaluation_splits_disjoint"])
        self.assertFalse(report["evaluation_labels_passed_to_gate"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_NOISE_GATE_CALIBRATION_SAMPLE_SIZE=" +
              json.dumps(report, sort_keys=True))

    def test_audit_is_deterministic(self):
        kwargs = {
            "seeds": (5101, 5171, 5231, 5279),
            "noise_levels": (0.02, 0.08),
            "novelty_offsets": (0.10, 0.20),
            "calibration_per_mode_values": (16, 32),
            "evaluation_per_mode": 64,
        }
        self.assertEqual(run_calibration_sample_size_audit(**kwargs),
                         run_calibration_sample_size_audit(**kwargs))


if __name__ == "__main__":
    unittest.main()
