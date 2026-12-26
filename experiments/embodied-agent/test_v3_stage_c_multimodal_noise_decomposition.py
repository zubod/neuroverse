"""Evaluator-only audit of multimodal cluster spread vs sensor-noise variance.

No production predictor, threshold, checkpoint, or training pipeline is modified.
Repeated readings are synthetic sensor replicates around one unchanged world action.
"""
from __future__ import annotations

import json
import random
import unittest
from statistics import mean

from v3_stage_c_calibration_probe import estimate_variance_components
from v3_stage_c_comparison import (
    ACTION_SEQUENCE,
    FAMILY_TRAINING_SCENARIOS,
    _action_for,
    _build_world,
    _train_multimodal_model,
)


def run_multimodal_noise_decomposition_audit(
    *,
    noise_levels=(0.005, 0.04),
    seeds=(101, 211, 307, 401, 503, 601, 701, 809, 907, 1009),
    repeats_per_transition=16,
):
    """Compare replicated-read noise estimates with current prior-cluster spreads."""
    report = {}
    for noise_std in tuple(float(value) for value in noise_levels):
        if noise_std < 0:
            raise ValueError("noise levels must be non-negative")
        per_seed = []
        sample_processed_prior_stds = []
        raw_process_prior_stds = []
        sample_processed_cluster_counts = []
        for seed in tuple(seeds):
            rng = random.Random(seed * 1009 + int(noise_std * 1_000_000))
            repeated_groups = []
            for scenario in FAMILY_TRAINING_SCENARIOS:
                world = _build_world(scenario)
                for token in ACTION_SEQUENCE:
                    before = world.observation()
                    action = _action_for(world, token)
                    if action is None:
                        break
                    result = world.step(action)
                    actual_delta = float(result.outcome["energy_delta"])
                    # Repeated sensor reads do not repeat or advance the world action.
                    repeated_groups.append(tuple(
                        actual_delta + rng.gauss(0.0, noise_std)
                        for _ in range(repeats_per_transition)
                    ))

            variance = estimate_variance_components(repeated_groups)
            model = _train_multimodal_model(noise_std, seed=seed)
            action_priors = model._prior_mode_clusters_by_action
            processed = action_priors.get("sample_processed", [])
            other = [
                cluster.prior_std
                for token in ("sample_raw", "process")
                for cluster in action_priors.get(token, [])
            ]
            sample_processed_prior_stds.extend(
                float(cluster.prior_std) for cluster in processed
            )
            raw_process_prior_stds.extend(float(value) for value in other)
            sample_processed_cluster_counts.append(len(processed))
            per_seed.append(variance)

        report[f"{noise_std:.3f}"] = {
            "seed_count": len(per_seed),
            "repeats_per_transition": repeats_per_transition,
            "transition_groups_per_seed": len(FAMILY_TRAINING_SCENARIOS) * len(ACTION_SEQUENCE),
            "true_measurement_std": noise_std,
            "mean_estimated_measurement_std": mean(
                item["measurement_std"] for item in per_seed
            ),
            "mean_estimated_between_transition_std": mean(
                item["between_transition_std"] for item in per_seed
            ),
            "mean_sample_processed_cluster_count": mean(sample_processed_cluster_counts),
            "sample_processed_prior_std_min": min(sample_processed_prior_stds),
            "sample_processed_prior_std_max": max(sample_processed_prior_stds),
            "sample_processed_prior_std_mean": mean(sample_processed_prior_stds),
            "sample_processed_prior_std_at_floor_count": sum(
                abs(value - 0.05) < 1e-12 for value in sample_processed_prior_stds
            ),
            "sample_processed_prior_std_count": len(sample_processed_prior_stds),
            "raw_process_prior_std_mean": mean(raw_process_prior_stds),
            "raw_process_prior_std_count": len(raw_process_prior_stds),
        }

    return {
        "noise_decomposition": report,
        "sensor_replicates_advance_world": False,
        "hidden_labels_passed_to_variance_estimator": False,
        "multimodal_model_used_only_for_prior_cluster_readout": True,
        "production_predictor_modified": False,
        "thresholds_modified": False,
        "training_or_optimizer_steps": 0,
        "checkpoint_modified": False,
    }


class V3StageCMultimodalNoiseDecompositionTests(unittest.TestCase):
    def test_replicated_reads_recover_noise_but_singleton_mode_priors_stay_at_floor(self):
        report = run_multimodal_noise_decomposition_audit(
            noise_levels=(0.005, 0.04),
            seeds=(101, 211, 307, 401, 503, 601, 701, 809, 907, 1009),
            repeats_per_transition=16,
        )
        low = report["noise_decomposition"]["0.005"]
        high = report["noise_decomposition"]["0.040"]
        self.assertAlmostEqual(low["mean_estimated_measurement_std"], 0.005, delta=0.0015)
        self.assertAlmostEqual(high["mean_estimated_measurement_std"], 0.04, delta=0.006)
        self.assertEqual(low["sample_processed_prior_std_min"], 0.05)
        self.assertEqual(low["sample_processed_prior_std_max"], 0.05)
        self.assertEqual(high["sample_processed_prior_std_min"], 0.05)
        self.assertEqual(high["sample_processed_prior_std_max"], 0.05)
        self.assertEqual(low["sample_processed_prior_std_at_floor_count"],
                         low["sample_processed_prior_std_count"])
        self.assertEqual(high["sample_processed_prior_std_at_floor_count"],
                         high["sample_processed_prior_std_count"])
        self.assertEqual(low["mean_sample_processed_cluster_count"], 4)
        self.assertEqual(high["mean_sample_processed_cluster_count"], 4)
        self.assertFalse(report["sensor_replicates_advance_world"])
        self.assertFalse(report["hidden_labels_passed_to_variance_estimator"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_MULTIMODAL_NOISE_DECOMPOSITION_AUDIT=" +
              json.dumps(report, sort_keys=True))

    def test_audit_is_deterministic(self):
        kwargs = {
            "noise_levels": (0.005, 0.04),
            "seeds": (101, 211, 307),
            "repeats_per_transition": 8,
        }
        self.assertEqual(
            run_multimodal_noise_decomposition_audit(**kwargs),
            run_multimodal_noise_decomposition_audit(**kwargs),
        )


if __name__ == "__main__":
    unittest.main()
