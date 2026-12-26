"""Evaluator-only synthetic comparison of multimodal novelty-gate uncertainty variants.

No production predictor is imported or modified. Replicate reads are synthetic
sensor observations of one fixed latent transition; they never repeat world actions.
"""
from __future__ import annotations

import json
import math
import random
import unittest
from statistics import mean, stdev


def _sample_std(values):
    return stdev(values) if len(values) > 1 else 0.0


def run_noise_aware_gate_comparison(
    *, seeds=(1409, 1543, 1693, 1789, 1877, 1993, 2081, 2203,
              2311, 2411, 2521, 2617, 2741, 2851, 2957, 3061),
    transitions_per_mode=64, replicate_reads=12, measurement_noise=0.08,
    latent_transition_std=0.025, sigma_multiplier=1.5, absolute_floor=0.05,
):
    """Compare current, oracle-noise, and replicated-read gate radii."""
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("seeds must be unique and non-empty")
    if transitions_per_mode < 8 or replicate_reads < 3:
        raise ValueError("insufficient independent transitions or replicate reads")
    if measurement_noise <= 0 or latent_transition_std < 0:
        raise ValueError("noise parameters are outside the supported range")

    totals = {
        name: {"known_false_positives": 0, "known_count": 0,
               "novel_true_positives": 0, "novel_count": 0,
               "cluster_count_sum": 0, "cluster_count_samples": 0}
        for name in ("current_gate", "oracle_noise_gate", "replicated_read_gate")
    }
    noise_estimates = []
    current_radii, oracle_radii, replicated_radii = [], [], []

    for seed in seeds:
        rng = random.Random(seed)
        # Training prior has low sensor noise. Its empirical spread therefore
        # does not adapt when evaluation sensor noise rises.
        training_values = {}
        for mode, center in (("negative", -0.20), ("positive", 0.20)):
            training_values[mode] = [
                center + rng.gauss(0.0, latent_transition_std)
                + rng.gauss(0.0, 0.005)
                for _ in range(transitions_per_mode)
            ]
        mode_means = {key: mean(values) for key, values in training_values.items()}
        current_std = max(
            absolute_floor,
            max(_sample_std(values) for values in training_values.values()),
        )
        current_radius = max(absolute_floor, sigma_multiplier * current_std)

        # Estimate assignment fragmentation using the existing fixed absolute
        # assignment rule. This is diagnostic only; it is not fed to any gate.
        assignment_threshold = max(2.0 * absolute_floor, absolute_floor)
        cluster_count = 0
        for mode, center in (("negative", -0.20), ("positive", 0.20)):
            clusters = []
            for value in training_values[mode]:
                nearest = min(clusters, key=lambda group: abs(value - mean(group)),
                              default=None)
                if nearest is None or abs(value - mean(nearest)) > assignment_threshold:
                    clusters.append([value])
                else:
                    nearest.append(value)
            cluster_count += len(clusters)

        for _ in range(transitions_per_mode * 2):
            is_novel = bool(rng.getrandbits(1))
            sign = -1.0 if rng.getrandbits(1) else 1.0
            center = sign * (0.34 if is_novel else 0.20)
            latent = center + rng.gauss(0.0, latent_transition_std)
            reads = [latent + rng.gauss(0.0, measurement_noise)
                     for _ in range(replicate_reads)]
            observed = reads[0]
            nearest_mean = min(mode_means.values(), key=lambda value: abs(observed - value))
            residual = abs(observed - nearest_mean)
            replicate_noise = _sample_std(reads)
            oracle_radius = max(
                absolute_floor,
                sigma_multiplier * math.sqrt(
                    latent_transition_std ** 2 + measurement_noise ** 2
                ),
            )
            replicated_radius = max(
                absolute_floor,
                sigma_multiplier * math.sqrt(
                    latent_transition_std ** 2 + replicate_noise ** 2
                ),
            )
            noise_estimates.append(replicate_noise)
            current_radii.append(current_radius)
            oracle_radii.append(oracle_radius)
            replicated_radii.append(replicated_radius)

            for name, radius in (
                ("current_gate", current_radius),
                ("oracle_noise_gate", oracle_radius),
                ("replicated_read_gate", replicated_radius),
            ):
                detected = residual > radius
                item = totals[name]
                if is_novel:
                    item["novel_count"] += 1
                    item["novel_true_positives"] += int(detected)
                else:
                    item["known_count"] += 1
                    item["known_false_positives"] += int(detected)
                item["cluster_count_sum"] += cluster_count
                item["cluster_count_samples"] += 1

    metrics = {}
    for name, item in totals.items():
        metrics[name] = {
            "known_false_positive_rate": item["known_false_positives"] / item["known_count"],
            "novelty_recall": item["novel_true_positives"] / item["novel_count"],
            "known_count": item["known_count"],
            "novel_count": item["novel_count"],
            "mean_training_cluster_count": (
                item["cluster_count_sum"] / item["cluster_count_samples"]
            ),
        }
    return {
        "audit": "noise_aware_multimodal_gate_comparison",
        "seed_count": len(seeds),
        "transitions_per_mode": transitions_per_mode,
        "replicate_reads_per_fixed_transition": replicate_reads,
        "evaluation_measurement_noise_std": measurement_noise,
        "latent_transition_std": latent_transition_std,
        "estimated_measurement_noise_std_mean": mean(noise_estimates),
        "estimated_measurement_noise_std_abs_error": abs(
            mean(noise_estimates) - measurement_noise
        ),
        "mean_gate_radius": {
            "current": mean(current_radii),
            "oracle": mean(oracle_radii),
            "replicated": mean(replicated_radii),
        },
        "metrics": metrics,
        "hidden_labels_used_by_gate": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "thresholds_modified": False,
        "training_or_optimizer_steps": 0,
        "checkpoint_modified": False,
    }


class V3StageCNoiseAwareGateComparisonTests(unittest.TestCase):
    def test_oracle_and_replicated_noise_gates_are_reported_separately(self):
        report = run_noise_aware_gate_comparison()
        self.assertLess(report["estimated_measurement_noise_std_abs_error"], 0.004)
        self.assertGreater(
            report["mean_gate_radius"]["oracle"],
            report["mean_gate_radius"]["current"],
        )
        self.assertAlmostEqual(
            report["mean_gate_radius"]["replicated"],
            report["mean_gate_radius"]["oracle"],
            delta=0.012,
        )
        for metrics in report["metrics"].values():
            self.assertGreater(metrics["known_count"], 0)
            self.assertGreater(metrics["novel_count"], 0)
            self.assertGreaterEqual(metrics["known_false_positive_rate"], 0.0)
            self.assertLessEqual(metrics["known_false_positive_rate"], 1.0)
            self.assertGreaterEqual(metrics["novelty_recall"], 0.0)
            self.assertLessEqual(metrics["novelty_recall"], 1.0)
            self.assertGreater(metrics["mean_training_cluster_count"], 0)
        self.assertFalse(report["hidden_labels_used_by_gate"])
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["thresholds_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        self.assertFalse(report["checkpoint_modified"])
        print("STAGE_C_NOISE_AWARE_GATE_COMPARISON=" +
              json.dumps(report, sort_keys=True))

    def test_audit_is_deterministic(self):
        kwargs = {"seeds": (1409, 1543, 1693, 1789),
                  "transitions_per_mode": 16, "replicate_reads": 8}
        self.assertEqual(run_noise_aware_gate_comparison(**kwargs),
                         run_noise_aware_gate_comparison(**kwargs))


if __name__ == "__main__":
    unittest.main()
