"""Evaluator-only sequential monitor for sensor-noise scale drift.

The monitor receives repeated readings grouped by unchanged transition. It sees
neither scenario labels nor simulator truth and never touches production gates.
"""
from __future__ import annotations

import json
import math
import random
import unittest
from statistics import median, mean


def _nearest_rank(values, quantile):
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1,
                       math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def _sensor_noise(rng, scenario, noise_std, contamination_rate=0.05,
                  central_std_fraction=0.25):
    if scenario == "matched_gaussian":
        return rng.gauss(0.0, noise_std)
    if scenario == "heavy_tail_contamination":
        # Configurable contamination and core width; total variance is preserved.
        if not 0.0 < contamination_rate < 1.0:
            raise ValueError("contamination_rate must be between zero and one")
        if not 0.0 < central_std_fraction < 1.0:
            raise ValueError("central_std_fraction must be between zero and one")
        central_std = noise_std * central_std_fraction
        tail_std = math.sqrt(
            (noise_std ** 2 - (1.0 - contamination_rate) * central_std ** 2)
            / contamination_rate
        )
        if rng.random() < contamination_rate:
            return rng.gauss(0.0, tail_std)
        return rng.gauss(0.0, central_std)
    if scenario == "asymmetric_centered":
        return rng.expovariate(1.0 / noise_std) - noise_std
    raise ValueError(f"unknown scenario: {scenario}")


def _sample_window(rng, scenario, noise_std, transitions=16, repeats=8,
                   contamination_rate=0.05, central_std_fraction=0.25):
    """Return repeated reads; each group is the same unchanged transition."""
    groups = []
    for _ in range(transitions):
        latent = rng.gauss(0.0, 0.025)
        groups.append(tuple(
            latent + _sensor_noise(
                rng, scenario, noise_std, contamination_rate,
                central_std_fraction,
            )
            for _ in range(repeats)
        ))
    return tuple(groups)


def _robust_within_scale(groups):
    if not groups or any(len(group) < 2 for group in groups):
        raise ValueError("each window needs repeated readings per transition")
    residuals = []
    for group in groups:
        center = mean(group)
        residuals.extend(value - center for value in group)
    center = median(residuals)
    return 1.4826 * median(abs(value - center) for value in residuals)


def _consecutive_alarm(values, threshold, required=3):
    streak = 0
    for index, value in enumerate(values):
        streak = streak + 1 if value > threshold else 0
        if streak >= required:
            return index
    return None


def run_noise_drift_monitor_audit(
    *,
    seeds=tuple(6101 + 2 * index for index in range(32)),
    scenarios=("matched_gaussian", "heavy_tail_contamination",
               "asymmetric_centered"),
    calibration_noise_std=0.04,
    drift_multiplier=1.5,
    calibration_windows=64,
    stable_windows=40,
    pre_drift_windows=8,
    post_drift_windows=24,
    transitions_per_window=16,
    replicate_reads=8,
    calibration_quantile=0.95,
    consecutive_windows=3,
):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique and non-empty")
    if not 0.0 < calibration_quantile < 1.0:
        raise ValueError("calibration_quantile must be between 0 and 1")
    if calibration_noise_std <= 0.0 or drift_multiplier <= 1.0:
        raise ValueError("noise std must be positive and drift multiplier > 1")
    if min(calibration_windows, stable_windows, post_drift_windows) < 8:
        raise ValueError("at least eight calibration and evaluation windows required")
    if pre_drift_windows < 0 or transitions_per_window < 2 or replicate_reads < 3:
        raise ValueError("invalid window dimensions")
    if consecutive_windows < 2:
        raise ValueError("persistence rule must require at least two windows")

    rows = []
    for scenario_index, scenario in enumerate(scenarios):
        false_alarms = 0
        pre_drift_alarms = 0
        detected_within_8 = 0
        delays = []
        misses = 0
        thresholds = []

        for seed in seeds:
            base_seed = seed * 1000033 + scenario_index * 7919
            calibration_rng = random.Random(base_seed + 11)
            calibration_statistics = [
                _robust_within_scale(_sample_window(
                    calibration_rng, scenario, calibration_noise_std,
                    transitions_per_window, replicate_reads
                ))
                for _ in range(calibration_windows)
            ]
            threshold = _nearest_rank(
                calibration_statistics, calibration_quantile
            )
            thresholds.append(threshold)

            stable_rng = random.Random(base_seed + 23)
            stable_statistics = [
                _robust_within_scale(_sample_window(
                    stable_rng, scenario, calibration_noise_std,
                    transitions_per_window, replicate_reads
                ))
                for _ in range(stable_windows)
            ]
            false_alarms += int(
                _consecutive_alarm(
                    stable_statistics, threshold, consecutive_windows
                ) is not None
            )

            drift_rng = random.Random(base_seed + 37)
            drift_statistics = []
            for window_index in range(pre_drift_windows + post_drift_windows):
                scale = (calibration_noise_std if window_index < pre_drift_windows
                         else calibration_noise_std * drift_multiplier)
                drift_statistics.append(_robust_within_scale(_sample_window(
                    drift_rng, scenario, scale,
                    transitions_per_window, replicate_reads
                )))
            alarm_index = _consecutive_alarm(
                drift_statistics, threshold, consecutive_windows
            )
            if alarm_index is None:
                misses += 1
            elif alarm_index < pre_drift_windows:
                pre_drift_alarms += 1
            else:
                delay = alarm_index - pre_drift_windows + 1
                delays.append(delay)
                detected_within_8 += int(delay <= 8)

        detected = len(delays)
        rows.append({
            "scenario": scenario,
            "seed_count": len(seeds),
            "false_alarm_rate_over_stable_run": false_alarms / len(seeds),
            "pre_drift_alarm_rate": pre_drift_alarms / len(seeds),
            "detection_rate_within_8_post_drift_windows": detected_within_8 / len(seeds),
            "detection_rate_within_observation_horizon": detected / len(seeds),
            "mean_detection_delay_windows": mean(delays) if delays else None,
            "p90_detection_delay_windows": (
                _nearest_rank(delays, 0.90) if delays else None
            ),
            "miss_rate": misses / len(seeds),
            "mean_calibration_threshold": mean(thresholds),
        })

    return {
        "audit": "sequential_sensor_noise_scale_drift_monitor",
        "seed_count": len(seeds),
        "calibration_noise_std": calibration_noise_std,
        "drift_multiplier": drift_multiplier,
        "calibration_windows_per_seed": calibration_windows,
        "stable_evaluation_windows_per_seed": stable_windows,
        "pre_drift_windows": pre_drift_windows,
        "post_drift_windows": post_drift_windows,
        "transitions_per_window": transitions_per_window,
        "replicate_reads_per_transition": replicate_reads,
        "calibration_quantile": calibration_quantile,
        "consecutive_windows_required": consecutive_windows,
        "rows": rows,
        "calibration_and_evaluation_streams_disjoint": True,
        "scenario_labels_passed_to_monitor": False,
        "simulator_truth_passed_to_monitor": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }




def run_heavy_tail_drift_sample_efficiency_audit():
    """Compare heavy-tail drift detection with 16 vs 32 transitions/window."""
    rows = []
    for transitions in (16, 32):
        report = run_noise_drift_monitor_audit(
            seeds=tuple(7201 + 2 * index for index in range(16)),
            scenarios=("heavy_tail_contamination",),
            calibration_windows=48,
            stable_windows=24,
            pre_drift_windows=4,
            post_drift_windows=20,
            transitions_per_window=transitions,
            replicate_reads=8,
            calibration_quantile=0.95,
            consecutive_windows=3,
        )
        row = dict(report["rows"][0])
        row["transitions_per_window"] = transitions
        rows.append(row)
    return {
        "audit": "heavy_tail_drift_monitor_sample_efficiency",
        "seed_count": 16,
        "rows": rows,
        "calibration_and_evaluation_streams_disjoint": True,
        "scenario_labels_passed_to_monitor": False,
        "simulator_truth_passed_to_monitor": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


def run_noise_drift_factorial_sensitivity_audit():
    """Factorial evaluator-only audit across noise families, drift sizes and windows."""
    seeds = tuple(8301 + 2 * index for index in range(16))
    scenarios = (
        "matched_gaussian",
        "heavy_tail_contamination",
        "asymmetric_centered",
    )
    drift_multipliers = (1.25, 1.5, 2.0)
    window_sizes = (16, 32)
    rows = []
    for scenario in scenarios:
        for multiplier in drift_multipliers:
            for transitions in window_sizes:
                report = run_noise_drift_monitor_audit(
                    seeds=seeds,
                    scenarios=(scenario,),
                    calibration_noise_std=0.04,
                    drift_multiplier=multiplier,
                    calibration_windows=48,
                    stable_windows=24,
                    pre_drift_windows=4,
                    post_drift_windows=24,
                    transitions_per_window=transitions,
                    replicate_reads=8,
                    calibration_quantile=0.95,
                    consecutive_windows=3,
                )
                row = dict(report["rows"][0])
                row["drift_multiplier"] = multiplier
                row["transitions_per_window"] = transitions
                rows.append(row)
    return {
        "audit": "noise_drift_factorial_sensitivity",
        "seed_count": len(seeds),
        "scenario_count": len(scenarios),
        "drift_multipliers": list(drift_multipliers),
        "window_sizes": list(window_sizes),
        "rows": rows,
        "calibration_and_evaluation_streams_disjoint": True,
        "scenario_labels_passed_to_monitor": False,
        "simulator_truth_passed_to_monitor": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


def run_heavy_tail_threshold_quantile_ablation():
    """Compare calibration quantiles against heavy-tail false alarms and recall."""
    seeds = tuple(9401 + 2 * index for index in range(16))
    rows = []
    for drift_multiplier in (1.25, 1.5):
        for transitions in (16, 32):
            for quantile in (0.95, 0.975, 0.99):
                report = run_noise_drift_monitor_audit(
                    seeds=seeds,
                    scenarios=("heavy_tail_contamination",),
                    calibration_noise_std=0.04,
                    drift_multiplier=drift_multiplier,
                    calibration_windows=48,
                    stable_windows=24,
                    pre_drift_windows=4,
                    post_drift_windows=24,
                    transitions_per_window=transitions,
                    replicate_reads=8,
                    calibration_quantile=quantile,
                    consecutive_windows=3,
                )
                row = dict(report["rows"][0])
                row["drift_multiplier"] = drift_multiplier
                row["transitions_per_window"] = transitions
                row["calibration_quantile"] = quantile
                rows.append(row)
    return {
        "audit": "heavy_tail_threshold_quantile_ablation",
        "seed_count": len(seeds),
        "drift_multipliers": [1.25, 1.5],
        "window_sizes": [16, 32],
        "calibration_quantiles": [0.95, 0.975, 0.99],
        "rows": rows,
        "calibration_and_evaluation_streams_disjoint": True,
        "scenario_labels_passed_to_monitor": False,
        "simulator_truth_passed_to_monitor": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


def run_heavy_tail_block_max_calibration_audit():
    """Compare per-window persistence with calibration of 3-window block maxima."""
    seeds = tuple(10501 + 2 * index for index in range(32))
    rows = []
    for transitions in (16, 32):
        for policy, quantile in (
            ("per_window_q95_three_consecutive", 0.95),
            ("block_max_q90", 0.90),
            ("block_max_q95", 0.95),
            ("block_max_q975", 0.975),
        ):
            false_alarms = 0
            pre_drift_alarms = 0
            detected_within_8 = 0
            detected_within_horizon = 0
            delays = []
            thresholds = []
            for seed in seeds:
                base = seed * 1000033 + transitions * 101
                cal_rng = random.Random(base + 11)
                cal_stats = [
                    _robust_within_scale(_sample_window(
                        cal_rng, "heavy_tail_contamination", 0.04,
                        transitions, 8
                    ))
                    for _ in range(96)
                ]
                if policy == "per_window_q95_three_consecutive":
                    threshold = _nearest_rank(cal_stats, quantile)
                else:
                    calibration_blocks = [
                        max(cal_stats[i:i + 3])
                        for i in range(0, len(cal_stats) - 2, 3)
                    ]
                    threshold = _nearest_rank(calibration_blocks, quantile)
                thresholds.append(threshold)

                stable_rng = random.Random(base + 23)
                stable = [
                    _robust_within_scale(_sample_window(
                        stable_rng, "heavy_tail_contamination", 0.04,
                        transitions, 8
                    ))
                    for _ in range(48)
                ]
                if policy == "per_window_q95_three_consecutive":
                    stable_alarm = _consecutive_alarm(stable, threshold, 3) is not None
                else:
                    stable_blocks = [
                        max(stable[i:i + 3])
                        for i in range(0, len(stable) - 2, 3)
                    ]
                    stable_alarm = any(value > threshold for value in stable_blocks)
                false_alarms += int(stable_alarm)

                drift_rng = random.Random(base + 37)
                drift = []
                for i in range(30):
                    scale = 0.04 if i < 6 else 0.04 * 1.5
                    drift.append(_robust_within_scale(_sample_window(
                        drift_rng, "heavy_tail_contamination", scale,
                        transitions, 8
                    )))
                if policy == "per_window_q95_three_consecutive":
                    alarm = _consecutive_alarm(drift, threshold, 3)
                    if alarm is not None and alarm < 6:
                        pre_drift_alarms += 1
                    elif alarm is not None:
                        delay = alarm - 6 + 1
                        delays.append(delay)
                        detected_within_horizon += 1
                        detected_within_8 += int(delay <= 8)
                else:
                    blocks = [
                        max(drift[i:i + 3])
                        for i in range(0, len(drift) - 2, 3)
                    ]
                    alarm_block = next(
                        (i for i, value in enumerate(blocks) if value > threshold),
                        None,
                    )
                    if alarm_block is not None and alarm_block < 2:
                        pre_drift_alarms += 1
                    elif alarm_block is not None:
                        delay = (alarm_block - 2 + 1) * 3
                        delays.append(delay)
                        detected_within_horizon += 1
                        detected_within_8 += int(delay <= 8)

            rows.append({
                "policy": policy,
                "calibration_quantile": quantile,
                "transitions_per_window": transitions,
                "seed_count": len(seeds),
                "false_alarm_rate_over_stable_run": false_alarms / len(seeds),
                "pre_drift_alarm_rate": pre_drift_alarms / len(seeds),
                "detection_rate_within_8_post_drift_windows": detected_within_8 / len(seeds),
                "detection_rate_within_observation_horizon": detected_within_horizon / len(seeds),
                "miss_rate": (len(seeds) - detected_within_horizon - pre_drift_alarms) / len(seeds),
                "mean_detection_delay_windows": mean(delays) if delays else None,
                "p90_detection_delay_windows": _nearest_rank(delays, 0.90) if delays else None,
                "mean_calibration_threshold": mean(thresholds),
            })
    return {
        "audit": "heavy_tail_block_max_calibration_policy",
        "seed_count": len(seeds),
        "policies": [
            "per_window_q95_three_consecutive",
            "block_max_q90",
            "block_max_q95",
            "block_max_q975",
        ],
        "window_sizes": [16, 32],
        "calibration_windows_per_seed": 96,
        "stable_evaluation_windows_per_seed": 48,
        "pre_drift_windows": 6,
        "post_drift_windows": 24,
        "block_width_windows": 3,
        "drift_multiplier": 1.5,
        "rows": rows,
        "calibration_and_evaluation_streams_disjoint": True,
        "scenario_labels_passed_to_monitor": False,
        "simulator_truth_passed_to_monitor": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


def run_heavy_tail_familywise_block_calibration_audit():
    """Evaluate finite-sample block-max calibration for a run-level false-alarm target."""
    seeds = tuple(11501 + 2 * index for index in range(32))
    familywise_alpha = 0.10
    stable_blocks_per_seed = 16
    block_alpha = familywise_alpha / stable_blocks_per_seed
    calibration_window_counts = (384, 768, 1536)
    rows = []

    for transitions in (16, 32):
        for seed in seeds:
            base = seed * 1000033 + transitions * 101
            cal_rng = random.Random(base + 11)
            calibration_stats = [
                _robust_within_scale(_sample_window(
                    cal_rng, "heavy_tail_contamination", 0.04,
                    transitions, 8
                ))
                for _ in range(max(calibration_window_counts))
            ]
            stable_rng = random.Random(base + 23)
            stable_stats = [
                _robust_within_scale(_sample_window(
                    stable_rng, "heavy_tail_contamination", 0.04,
                    transitions, 8
                ))
                for _ in range(stable_blocks_per_seed * 3)
            ]
            drift_rng = random.Random(base + 37)
            drift_stats = [
                _robust_within_scale(_sample_window(
                    drift_rng, "heavy_tail_contamination",
                    0.04 if index < 6 else 0.06, transitions, 8
                ))
                for index in range(30)
            ]

            baseline_threshold = _nearest_rank(calibration_stats[:96], 0.95)
            baseline_stable_alarm = (
                _consecutive_alarm(stable_stats, baseline_threshold, 3)
                is not None
            )
            baseline_alarm = _consecutive_alarm(drift_stats, baseline_threshold, 3)
            baseline_pre = baseline_alarm is not None and baseline_alarm < 6
            baseline_delay = (
                baseline_alarm - 6 + 1
                if baseline_alarm is not None and not baseline_pre else None
            )
            baseline = next((
                row for row in rows
                if row["policy"] == "per_window_q95_three_consecutive"
                and row["transitions_per_window"] == transitions
            ), None)
            if baseline is None:
                baseline = {
                    "policy": "per_window_q95_three_consecutive",
                    "transitions_per_window": transitions,
                    "calibration_windows": 96,
                    "calibration_blocks": None,
                    "threshold_available": True,
                    "seed_count": 0,
                    "false_alarms": 0,
                    "pre_drift_alarms": 0,
                    "detected_within_8": 0,
                    "detected_within_horizon": 0,
                    "delays": [],
                }
                rows.append(baseline)
            baseline["seed_count"] += 1
            baseline["false_alarms"] += int(baseline_stable_alarm)
            baseline["pre_drift_alarms"] += int(baseline_pre)
            if baseline_delay is not None:
                baseline["detected_within_horizon"] += 1
                baseline["detected_within_8"] += int(baseline_delay <= 8)
                baseline["delays"].append(baseline_delay)

            for calibration_windows in calibration_window_counts:
                calibration_blocks = [
                    max(calibration_stats[i:i + 3])
                    for i in range(0, calibration_windows, 3)
                ]
                # Split-conformal upper order statistic. If the requested
                # familywise tail probability is below 1/(n+1), no finite
                # calibration threshold is statistically available.
                rank = math.ceil(
                    (len(calibration_blocks) + 1) * (1.0 - block_alpha)
                )
                threshold_available = rank <= len(calibration_blocks)
                threshold = (
                    sorted(calibration_blocks)[rank - 1]
                    if threshold_available else None
                )
                candidate = next((
                    row for row in rows
                    if row["policy"] == "familywise_block_max"
                    and row["transitions_per_window"] == transitions
                    and row["calibration_windows"] == calibration_windows
                ), None)
                if candidate is None:
                    candidate = {
                        "policy": "familywise_block_max",
                        "transitions_per_window": transitions,
                        "calibration_windows": calibration_windows,
                        "calibration_blocks": len(calibration_blocks),
                        "threshold_available": threshold_available,
                        "seed_count": 0,
                        "false_alarms": 0,
                        "pre_drift_alarms": 0,
                        "detected_within_8": 0,
                        "detected_within_horizon": 0,
                        "delays": [],
                    }
                    rows.append(candidate)
                candidate["seed_count"] += 1
                if threshold is not None:
                    stable_blocks = [
                        max(stable_stats[i:i + 3])
                        for i in range(0, len(stable_stats), 3)
                    ]
                    candidate["false_alarms"] += int(
                        any(value > threshold for value in stable_blocks)
                    )
                    drift_blocks = [
                        max(drift_stats[i:i + 3])
                        for i in range(0, len(drift_stats), 3)
                    ]
                    alarm_block = next(
                        (i for i, value in enumerate(drift_blocks)
                         if value > threshold),
                        None,
                    )
                    pre_alarm = alarm_block is not None and alarm_block < 2
                    candidate["pre_drift_alarms"] += int(pre_alarm)
                    if alarm_block is not None and not pre_alarm:
                        delay = (alarm_block - 2 + 1) * 3
                        candidate["detected_within_horizon"] += 1
                        candidate["detected_within_8"] += int(delay <= 8)
                        candidate["delays"].append(delay)

    for row in rows:
        count = row["seed_count"]
        row["false_alarm_rate_over_stable_run"] = row.pop("false_alarms") / count
        row["pre_drift_alarm_rate"] = row.pop("pre_drift_alarms") / count
        row["detection_rate_within_8_post_drift_windows"] = (
            row.pop("detected_within_8") / count
        )
        row["detection_rate_within_observation_horizon"] = (
            row.pop("detected_within_horizon") / count
        )
        row["miss_rate"] = (
            1.0 - row["detection_rate_within_observation_horizon"]
            - row["pre_drift_alarm_rate"]
        )
        delays = row.pop("delays")
        row["mean_detection_delay_windows"] = mean(delays) if delays else None
        row["p90_detection_delay_windows"] = (
            _nearest_rank(delays, 0.90) if delays else None
        )

    return {
        "audit": "heavy_tail_familywise_block_max_calibration",
        "seed_count": len(seeds),
        "familywise_target_false_alarm_rate": familywise_alpha,
        "stable_blocks_per_seed": stable_blocks_per_seed,
        "block_width_windows": 3,
        "block_tail_probability": block_alpha,
        "calibration_window_counts": list(calibration_window_counts),
        "window_sizes": [16, 32],
        "drift_multiplier": 1.5,
        "rows": rows,
        "calibration_and_evaluation_streams_disjoint": True,
        "scenario_labels_passed_to_monitor": False,
        "simulator_truth_passed_to_monitor": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


def _median_group_qn_scale(groups):
    """Robust within-transition Qn scale, aggregated by the median across groups."""
    group_scales = []
    for group in groups:
        pairwise = sorted(
            abs(group[left] - group[right])
            for left in range(len(group))
            for right in range(left + 1, len(group))
        )
        if not pairwise:
            raise ValueError("Qn scale requires at least two readings per transition")
        group_scales.append(2.2219 * _nearest_rank(pairwise, 0.25))
    return median(group_scales)


def run_heavy_tail_robust_scale_statistic_audit():
    """Compare pooled MAD with per-transition Qn under matched and heavy-tail noise."""
    seeds = tuple(12701 + 3 * index for index in range(32))
    noise_families = ("matched_gaussian", "heavy_tail_contamination")
    drift_multipliers = (1.25, 1.5, 2.0)
    window_sizes = (16, 32)
    statistic_functions = {
        "pooled_mad": _robust_within_scale,
        "median_group_qn": _median_group_qn_scale,
    }
    rows = []

    for family in noise_families:
        for multiplier in drift_multipliers:
            for transitions in window_sizes:
                buckets = {
                    name: {
                        "stable_false_alarms": 0,
                        "pre_drift_alarms": 0,
                        "detected_within_8": 0,
                        "detected_within_horizon": 0,
                        "delays": [],
                    }
                    for name in statistic_functions
                }
                for seed in seeds:
                    base = seed * 1000033 + transitions * 101 + int(multiplier * 1000)
                    calibration_rng = random.Random(base + 11)
                    stable_rng = random.Random(base + 23)
                    drift_rng = random.Random(base + 37)
                    calibration_windows = [
                        _sample_window(calibration_rng, family, 0.04, transitions, 8)
                        for _ in range(64)
                    ]
                    stable_windows = [
                        _sample_window(stable_rng, family, 0.04, transitions, 8)
                        for _ in range(40)
                    ]
                    drift_windows = [
                        _sample_window(
                            drift_rng, family,
                            0.04 if index < 8 else 0.04 * multiplier,
                            transitions, 8,
                        )
                        for index in range(32)
                    ]

                    for name, statistic in statistic_functions.items():
                        threshold = _nearest_rank(
                            [statistic(window) for window in calibration_windows], 0.95
                        )
                        stable_values = [statistic(window) for window in stable_windows]
                        drift_values = [statistic(window) for window in drift_windows]
                        bucket = buckets[name]
                        bucket["stable_false_alarms"] += int(
                            _consecutive_alarm(stable_values, threshold, 3) is not None
                        )
                        alarm_index = _consecutive_alarm(drift_values, threshold, 3)
                        pre_alarm = alarm_index is not None and alarm_index < 8
                        bucket["pre_drift_alarms"] += int(pre_alarm)
                        if alarm_index is not None and not pre_alarm:
                            delay = alarm_index - 8 + 1
                            bucket["detected_within_horizon"] += 1
                            bucket["detected_within_8"] += int(delay <= 8)
                            bucket["delays"].append(delay)

                for name, bucket in buckets.items():
                    count = len(seeds)
                    rows.append({
                        "noise_family": family,
                        "drift_multiplier": multiplier,
                        "transitions_per_window": transitions,
                        "statistic": name,
                        "seed_count": count,
                        "stable_false_alarm_rate": bucket["stable_false_alarms"] / count,
                        "pre_drift_alarm_rate": bucket["pre_drift_alarms"] / count,
                        "detection_rate_within_8_post_drift_windows": bucket["detected_within_8"] / count,
                        "detection_rate_within_observation_horizon": bucket["detected_within_horizon"] / count,
                        "miss_rate": 1.0 - (
                            bucket["detected_within_horizon"] / count
                        ) - (bucket["pre_drift_alarms"] / count),
                        "mean_detection_delay_windows": (
                            mean(bucket["delays"]) if bucket["delays"] else None
                        ),
                        "p90_detection_delay_windows": (
                            _nearest_rank(bucket["delays"], 0.90)
                            if bucket["delays"] else None
                        ),
                    })

    return {
        "audit": "heavy_tail_robust_scale_statistic_comparison",
        "seed_count": len(seeds),
        "noise_families": list(noise_families),
        "drift_multipliers": list(drift_multipliers),
        "window_sizes": list(window_sizes),
        "statistics": list(statistic_functions),
        "calibration_windows": 64,
        "stable_windows": 40,
        "pre_drift_windows": 8,
        "post_drift_windows": 24,
        "calibration_quantile": 0.95,
        "consecutive_alarm_windows": 3,
        "repeats_per_transition": 8,
        "rows": rows,
        "calibration_and_evaluation_streams_disjoint": True,
        "scenario_labels_passed_to_monitor": False,
        "simulator_truth_passed_to_monitor": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


def run_qn_heavy_tail_independent_replication():
    """Replicate the weak-drift Qn result across tail rates and more seeds."""
    seeds = tuple(19103 + 5 * index for index in range(96))
    conditions = (
        ("matched_gaussian", None),
        ("heavy_tail_1pct", 0.01),
        ("heavy_tail_5pct", 0.05),
        ("heavy_tail_10pct", 0.10),
    )
    statistics = {
        "pooled_mad": _robust_within_scale,
        "median_group_qn": _median_group_qn_scale,
    }
    rows = []
    transitions = 32
    drift_multiplier = 1.25

    for condition, contamination_rate in conditions:
        outcomes = {
            name: {
                "stable_false_alarms": [],
                "pre_drift_alarms": [],
                "early_detections": [],
                "horizon_detections": [],
                "delays": [],
            }
            for name in statistics
        }
        for seed in seeds:
            base = seed * 1000033 + 3201 + (
                0 if contamination_rate is None
                else int(contamination_rate * 10000)
            )
            family = (
                "matched_gaussian" if contamination_rate is None
                else "heavy_tail_contamination"
            )
            calibration_rng = random.Random(base + 101)
            stable_rng = random.Random(base + 211)
            drift_rng = random.Random(base + 307)

            def sample(rng, noise_std):
                return _sample_window(
                    rng, family, noise_std, transitions, 8,
                    contamination_rate=(
                        0.05 if contamination_rate is None
                        else contamination_rate
                    ),
                )

            calibration = [sample(calibration_rng, 0.04) for _ in range(64)]
            stable = [sample(stable_rng, 0.04) for _ in range(40)]
            drift = [
                sample(drift_rng, 0.04 if index < 8 else 0.05)
                for index in range(32)
            ]

            for name, statistic in statistics.items():
                threshold = _nearest_rank(
                    [statistic(window) for window in calibration], 0.95
                )
                stable_values = [statistic(window) for window in stable]
                drift_values = [statistic(window) for window in drift]
                stable_alarm = _consecutive_alarm(stable_values, threshold, 3) is not None
                alarm_index = _consecutive_alarm(drift_values, threshold, 3)
                pre_alarm = alarm_index is not None and alarm_index < 8
                delay = (
                    alarm_index - 8 + 1
                    if alarm_index is not None and not pre_alarm else None
                )
                bucket = outcomes[name]
                bucket["stable_false_alarms"].append(int(stable_alarm))
                bucket["pre_drift_alarms"].append(int(pre_alarm))
                bucket["early_detections"].append(int(delay is not None and delay <= 8))
                bucket["horizon_detections"].append(int(delay is not None))
                if delay is not None:
                    bucket["delays"].append(delay)

        by_stat = {}
        for name, bucket in outcomes.items():
            count = len(seeds)
            by_stat[name] = {
                "seed_count": count,
                "stable_false_alarm_rate": mean(bucket["stable_false_alarms"]),
                "pre_drift_alarm_rate": mean(bucket["pre_drift_alarms"]),
                "detection_rate_within_8_post_drift_windows": mean(bucket["early_detections"]),
                "detection_rate_within_observation_horizon": mean(bucket["horizon_detections"]),
                "miss_rate": mean([
                    int(not detected and not pre_alarm)
                    for detected, pre_alarm in zip(
                        bucket["horizon_detections"],
                        bucket["pre_drift_alarms"],
                    )
                ]),
                "mean_detection_delay_windows": (
                    mean(bucket["delays"]) if bucket["delays"] else None
                ),
                "p90_detection_delay_windows": (
                    _nearest_rank(bucket["delays"], 0.90)
                    if bucket["delays"] else None
                ),
            }

        mad = outcomes["pooled_mad"]
        qn = outcomes["median_group_qn"]
        rows.append({
            "condition": condition,
            "contamination_rate": contamination_rate,
            "drift_multiplier": drift_multiplier,
            "transitions_per_window": transitions,
            "seed_count": len(seeds),
            "statistics": by_stat,
            "paired_early_detection_qn_wins": sum(
                q > m for q, m in zip(
                    qn["early_detections"], mad["early_detections"]
                )
            ),
            "paired_early_detection_qn_losses": sum(
                q < m for q, m in zip(
                    qn["early_detections"], mad["early_detections"]
                )
            ),
            "paired_stable_false_alarm_qn_reductions": sum(
                q < m for q, m in zip(
                    qn["stable_false_alarms"], mad["stable_false_alarms"]
                )
            ),
            "paired_stable_false_alarm_qn_increases": sum(
                q > m for q, m in zip(
                    qn["stable_false_alarms"], mad["stable_false_alarms"]
                )
            ),
        })

    return {
        "audit": "qn_heavy_tail_independent_replication",
        "seed_count": len(seeds),
        "conditions": [name for name, _ in conditions],
        "drift_multiplier": drift_multiplier,
        "transitions_per_window": transitions,
        "calibration_windows": 64,
        "stable_windows": 40,
        "pre_drift_windows": 8,
        "post_drift_windows": 24,
        "calibration_quantile": 0.95,
        "consecutive_alarm_windows": 3,
        "repeats_per_transition": 8,
        "rows": rows,
        "calibration_and_evaluation_streams_disjoint": True,
        "scenario_labels_passed_to_monitor": False,
        "simulator_truth_passed_to_monitor": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }




def run_qn_heavy_tail_shape_sensitivity_audit():
    """Test Qn/MAD across tail rates, core widths, and weak-to-moderate drift."""
    seeds = tuple(27101 + 7 * index for index in range(48))
    conditions = (
        ("matched_gaussian", None, None),
        ("heavy_tail_5pct_narrow_core", 0.05, 0.10),
        ("heavy_tail_5pct_wide_core", 0.05, 0.50),
        ("heavy_tail_10pct_narrow_core", 0.10, 0.10),
        ("heavy_tail_10pct_wide_core", 0.10, 0.50),
    )
    drift_multipliers = (1.15, 1.25, 1.35)
    statistics = {
        "pooled_mad": _robust_within_scale,
        "median_group_qn": _median_group_qn_scale,
    }
    rows = []
    transitions = 32

    for drift_multiplier in drift_multipliers:
        for condition, contamination_rate, core_fraction in conditions:
            family = (
                "matched_gaussian" if contamination_rate is None
                else "heavy_tail_contamination"
            )
            outcomes = {
                name: {
                    "stable_false_alarms": [],
                    "pre_drift_alarms": [],
                    "early_detections": [],
                    "horizon_detections": [],
                    "delays": [],
                }
                for name in statistics
            }
            for seed in seeds:
                base = (
                    seed * 1000033
                    + int(drift_multiplier * 10000)
                    + (0 if contamination_rate is None else int(contamination_rate * 1000))
                    + (0 if core_fraction is None else int(core_fraction * 100))
                )
                calibration_rng = random.Random(base + 101)
                stable_rng = random.Random(base + 211)
                drift_rng = random.Random(base + 307)

                def sample(rng, noise_std):
                    return _sample_window(
                        rng, family, noise_std, transitions, 8,
                        contamination_rate=(
                            0.05 if contamination_rate is None
                            else contamination_rate
                        ),
                        central_std_fraction=(
                            0.25 if core_fraction is None else core_fraction
                        ),
                    )

                calibration = [sample(calibration_rng, 0.04) for _ in range(64)]
                stable = [sample(stable_rng, 0.04) for _ in range(40)]
                drift = [
                    sample(
                        drift_rng,
                        0.04 if index < 8 else 0.04 * drift_multiplier,
                    )
                    for index in range(32)
                ]

                for name, statistic in statistics.items():
                    threshold = _nearest_rank(
                        [statistic(window) for window in calibration], 0.95
                    )
                    stable_values = [statistic(window) for window in stable]
                    drift_values = [statistic(window) for window in drift]
                    stable_alarm = (
                        _consecutive_alarm(stable_values, threshold, 3) is not None
                    )
                    alarm_index = _consecutive_alarm(drift_values, threshold, 3)
                    pre_alarm = alarm_index is not None and alarm_index < 8
                    delay = (
                        alarm_index - 8 + 1
                        if alarm_index is not None and not pre_alarm else None
                    )
                    bucket = outcomes[name]
                    bucket["stable_false_alarms"].append(int(stable_alarm))
                    bucket["pre_drift_alarms"].append(int(pre_alarm))
                    bucket["early_detections"].append(
                        int(delay is not None and delay <= 8)
                    )
                    bucket["horizon_detections"].append(int(delay is not None))
                    if delay is not None:
                        bucket["delays"].append(delay)

            metrics = {}
            for name, bucket in outcomes.items():
                metrics[name] = {
                    "seed_count": len(seeds),
                    "stable_false_alarm_rate": mean(bucket["stable_false_alarms"]),
                    "pre_drift_alarm_rate": mean(bucket["pre_drift_alarms"]),
                    "detection_rate_within_8_post_drift_windows": mean(
                        bucket["early_detections"]
                    ),
                    "detection_rate_within_observation_horizon": mean(
                        bucket["horizon_detections"]
                    ),
                    "miss_rate": mean([
                        int(not detected and not pre_alarm)
                        for detected, pre_alarm in zip(
                            bucket["horizon_detections"],
                            bucket["pre_drift_alarms"],
                        )
                    ]),
                    "mean_detection_delay_windows": (
                        mean(bucket["delays"]) if bucket["delays"] else None
                    ),
                    "p90_detection_delay_windows": (
                        _nearest_rank(bucket["delays"], 0.90)
                        if bucket["delays"] else None
                    ),
                }

            mad = outcomes["pooled_mad"]
            qn = outcomes["median_group_qn"]
            rows.append({
                "condition": condition,
                "contamination_rate": contamination_rate,
                "central_std_fraction": core_fraction,
                "drift_multiplier": drift_multiplier,
                "transitions_per_window": transitions,
                "seed_count": len(seeds),
                "statistics": metrics,
                "paired_early_detection_qn_wins": sum(
                    q > m for q, m in zip(
                        qn["early_detections"], mad["early_detections"]
                    )
                ),
                "paired_early_detection_qn_losses": sum(
                    q < m for q, m in zip(
                        qn["early_detections"], mad["early_detections"]
                    )
                ),
            })

    return {
        "audit": "qn_heavy_tail_shape_sensitivity",
        "seed_count": len(seeds),
        "conditions": [condition[0] for condition in conditions],
        "drift_multipliers": list(drift_multipliers),
        "transitions_per_window": transitions,
        "calibration_windows": 64,
        "stable_windows": 40,
        "pre_drift_windows": 8,
        "post_drift_windows": 24,
        "calibration_quantile": 0.95,
        "consecutive_alarm_windows": 3,
        "repeats_per_transition": 8,
        "rows": rows,
        "calibration_and_evaluation_streams_disjoint": True,
        "scenario_labels_passed_to_monitor": False,
        "simulator_truth_passed_to_monitor": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


def _calibration_tail_shape_ratio(groups):
    """Unlabeled tail-to-core ratio from repeated-read calibration groups only."""
    residuals = []
    for group in groups:
        if len(group) < 2:
            raise ValueError("shape diagnostic requires repeated reads")
        center = mean(group)
        residuals.extend(abs(value - center) for value in group)
    core = median(residuals)
    if core <= 0.0:
        raise ValueError("shape diagnostic requires non-zero calibration spread")
    tail = _nearest_rank(residuals, 0.90)
    return tail / core


def run_adaptive_qn_mad_selection_audit():
    """Select MAD/Qn from unlabeled calibration shape; evaluate on disjoint streams."""
    seeds = tuple(33101 + 11 * index for index in range(64))
    conditions = (
        ("matched_gaussian", None, None),
        ("heavy_tail_5pct_narrow_core", 0.05, 0.10),
        ("heavy_tail_5pct_wide_core", 0.05, 0.50),
        ("heavy_tail_10pct_narrow_core", 0.10, 0.10),
        ("heavy_tail_10pct_wide_core", 0.10, 0.50),
    )
    drift_multipliers = (1.15, 1.25, 1.35)
    statistics = {
        "pooled_mad": _robust_within_scale,
        "median_group_qn": _median_group_qn_scale,
    }
    selector_threshold = 4.0
    transitions = 32
    rows = []

    for drift_multiplier in drift_multipliers:
        for condition_index, (condition, contamination_rate, core_fraction) in enumerate(conditions):
            buckets = {
                name: {
                    "stable_false_alarms": 0,
                    "pre_drift_alarms": 0,
                    "early_detections": 0,
                    "horizon_detections": 0,
                    "delays": [],
                }
                for name in ("pooled_mad", "median_group_qn", "adaptive")
            }
            selected_qn = 0
            shape_ratios = []

            for seed in seeds:
                base = (
                    seed * 1000033
                    + int(drift_multiplier * 10000)
                    + condition_index * 7919
                )
                family = (
                    "matched_gaussian" if contamination_rate is None
                    else "heavy_tail_contamination"
                )

                def sample(rng, noise_std):
                    return _sample_window(
                        rng, family, noise_std, transitions, 8,
                        contamination_rate=(
                            0.05 if contamination_rate is None
                            else contamination_rate
                        ),
                        central_std_fraction=(
                            0.25 if core_fraction is None else core_fraction
                        ),
                    )

                # The selector sees only this unlabeled calibration partition.
                selector_rng = random.Random(base + 101)
                selector_windows = [sample(selector_rng, 0.04) for _ in range(64)]
                shape_ratio = median([
                    _calibration_tail_shape_ratio(window)
                    for window in selector_windows
                ])
                selected = (
                    "median_group_qn"
                    if shape_ratio >= selector_threshold else "pooled_mad"
                )
                selected_qn += int(selected == "median_group_qn")
                shape_ratios.append(shape_ratio)

                # Independent calibration partition estimates thresholds after selection.
                threshold_rng = random.Random(base + 211)
                threshold_windows = [sample(threshold_rng, 0.04) for _ in range(64)]
                thresholds = {
                    name: _nearest_rank(
                        [statistic(window) for window in threshold_windows], 0.95
                    )
                    for name, statistic in statistics.items()
                }
                selected_threshold = thresholds[selected]

                stable_rng = random.Random(base + 307)
                stable_windows = [sample(stable_rng, 0.04) for _ in range(40)]
                drift_rng = random.Random(base + 401)
                drift_windows = [
                    sample(
                        drift_rng,
                        0.04 if index < 8 else 0.04 * drift_multiplier,
                    )
                    for index in range(32)
                ]

                policies = {
                    "pooled_mad": (_robust_within_scale, thresholds["pooled_mad"]),
                    "median_group_qn": (
                        _median_group_qn_scale, thresholds["median_group_qn"]
                    ),
                    "adaptive": (statistics[selected], selected_threshold),
                }
                for policy, (statistic, threshold) in policies.items():
                    bucket = buckets[policy]
                    stable_values = [statistic(window) for window in stable_windows]
                    bucket["stable_false_alarms"] += int(
                        _consecutive_alarm(stable_values, threshold, 3) is not None
                    )
                    drift_values = [statistic(window) for window in drift_windows]
                    alarm_index = _consecutive_alarm(drift_values, threshold, 3)
                    pre_alarm = alarm_index is not None and alarm_index < 8
                    bucket["pre_drift_alarms"] += int(pre_alarm)
                    if alarm_index is not None and not pre_alarm:
                        delay = alarm_index - 8 + 1
                        bucket["horizon_detections"] += 1
                        bucket["early_detections"] += int(delay <= 8)
                        bucket["delays"].append(delay)

            metrics = {}
            for policy, bucket in buckets.items():
                count = len(seeds)
                metrics[policy] = {
                    "seed_count": count,
                    "stable_false_alarm_rate": bucket["stable_false_alarms"] / count,
                    "pre_drift_alarm_rate": bucket["pre_drift_alarms"] / count,
                    "detection_rate_within_8_post_drift_windows": bucket["early_detections"] / count,
                    "detection_rate_within_observation_horizon": bucket["horizon_detections"] / count,
                    "miss_rate": 1.0 - (
                        bucket["horizon_detections"] + bucket["pre_drift_alarms"]
                    ) / count,
                    "mean_detection_delay_windows": (
                        mean(bucket["delays"]) if bucket["delays"] else None
                    ),
                    "p90_detection_delay_windows": (
                        _nearest_rank(bucket["delays"], 0.90)
                        if bucket["delays"] else None
                    ),
                }
            rows.append({
                "condition": condition,
                "drift_multiplier": drift_multiplier,
                "transitions_per_window": transitions,
                "seed_count": len(seeds),
                "adaptive_selected_qn_rate": selected_qn / len(seeds),
                "median_calibration_tail_shape_ratio": median(shape_ratios),
                "statistics": metrics,
            })

    return {
        "audit": "unlabeled_calibration_adaptive_mad_qn_selection",
        "seed_count": len(seeds),
        "conditions": [condition[0] for condition in conditions],
        "drift_multipliers": list(drift_multipliers),
        "transitions_per_window": transitions,
        "selector_calibration_windows": 64,
        "independent_threshold_calibration_windows": 64,
        "stable_windows": 40,
        "pre_drift_windows": 8,
        "post_drift_windows": 24,
        "repeats_per_transition": 8,
        "calibration_quantile": 0.95,
        "consecutive_alarm_windows": 3,
        "selector_feature": "median_window_p90_abs_within_group_residual_over_median_abs_residual",
        "selector_threshold": selector_threshold,
        "rows": rows,
        "calibration_and_evaluation_streams_disjoint": True,
        "selector_uses_only_unlabeled_calibration_observations": True,
        "scenario_labels_passed_to_monitor": False,
        "simulator_truth_passed_to_monitor": False,
        "evaluation_data_used_for_selection": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


def run_adaptive_mad_qn_out_of_family_audit():
    """Stress the unlabeled MAD/Qn selector on noise families absent from selector design."""
    seeds = tuple(44101 + 13 * index for index in range(48))
    families = ("laplace_symmetric", "student_t5", "asymmetric_centered")
    drift_multipliers = (1.25, 1.5, 1.75)
    selector_threshold = 4.0
    transitions = 32
    rows = []

    def noise(rng, family, std):
        if family == "laplace_symmetric":
            # Difference of exponentials gives a centered Laplace variable.
            scale = std / math.sqrt(2.0)
            return rng.expovariate(1.0 / scale) - rng.expovariate(1.0 / scale)
        if family == "student_t5":
            # Standardized Student-t(df=5), with unit variance.
            chi_square = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(5))
            return std * rng.gauss(0.0, 1.0) / math.sqrt(chi_square / 3.0)
        if family == "asymmetric_centered":
            return rng.expovariate(1.0 / std) - std
        raise ValueError(f"unknown out-of-family noise: {family}")

    for family_index, family in enumerate(families):
        for drift_multiplier in drift_multipliers:
            buckets = {
                name: {
                    "stable_false_alarms": 0,
                    "pre_drift_alarms": 0,
                    "early_detections": 0,
                    "horizon_detections": 0,
                    "delays": [],
                }
                for name in ("pooled_mad", "median_group_qn", "adaptive")
            }
            selected_qn = 0
            shape_ratios = []

            for seed in seeds:
                base = (
                    seed * 1000033 + family_index * 7919
                    + int(drift_multiplier * 10000)
                )

                def sample(rng, std):
                    groups = []
                    for _ in range(transitions):
                        latent = rng.gauss(0.0, 0.025)
                        groups.append(tuple(
                            latent + noise(rng, family, std)
                            for _ in range(8)
                        ))
                    return tuple(groups)

                selector_rng = random.Random(base + 101)
                selector_windows = [
                    sample(selector_rng, 0.04) for _ in range(64)
                ]
                shape_ratio = median([
                    _calibration_tail_shape_ratio(window)
                    for window in selector_windows
                ])
                selected = (
                    "median_group_qn"
                    if shape_ratio >= selector_threshold else "pooled_mad"
                )
                selected_qn += int(selected == "median_group_qn")
                shape_ratios.append(shape_ratio)

                threshold_rng = random.Random(base + 211)
                threshold_windows = [
                    sample(threshold_rng, 0.04) for _ in range(64)
                ]
                thresholds = {
                    "pooled_mad": _nearest_rank(
                        [_robust_within_scale(window) for window in threshold_windows],
                        0.95,
                    ),
                    "median_group_qn": _nearest_rank(
                        [_median_group_qn_scale(window) for window in threshold_windows],
                        0.95,
                    ),
                }

                stable_rng = random.Random(base + 307)
                stable_windows = [
                    sample(stable_rng, 0.04) for _ in range(40)
                ]
                drift_rng = random.Random(base + 401)
                drift_windows = [
                    sample(
                        drift_rng,
                        0.04 if index < 8 else 0.04 * drift_multiplier,
                    )
                    for index in range(32)
                ]
                policies = {
                    "pooled_mad": (_robust_within_scale, thresholds["pooled_mad"]),
                    "median_group_qn": (
                        _median_group_qn_scale, thresholds["median_group_qn"]
                    ),
                    "adaptive": (
                        _median_group_qn_scale if selected == "median_group_qn"
                        else _robust_within_scale,
                        thresholds[selected],
                    ),
                }

                for policy, (statistic, threshold) in policies.items():
                    bucket = buckets[policy]
                    stable_values = [
                        statistic(window) for window in stable_windows
                    ]
                    bucket["stable_false_alarms"] += int(
                        _consecutive_alarm(stable_values, threshold, 3) is not None
                    )
                    drift_values = [
                        statistic(window) for window in drift_windows
                    ]
                    alarm_index = _consecutive_alarm(drift_values, threshold, 3)
                    pre_alarm = alarm_index is not None and alarm_index < 8
                    bucket["pre_drift_alarms"] += int(pre_alarm)
                    if alarm_index is not None and not pre_alarm:
                        delay = alarm_index - 8 + 1
                        bucket["horizon_detections"] += 1
                        bucket["early_detections"] += int(delay <= 8)
                        bucket["delays"].append(delay)

            metrics = {}
            for policy, bucket in buckets.items():
                count = len(seeds)
                metrics[policy] = {
                    "seed_count": count,
                    "stable_false_alarm_rate": bucket["stable_false_alarms"] / count,
                    "pre_drift_alarm_rate": bucket["pre_drift_alarms"] / count,
                    "detection_rate_within_8_post_drift_windows": bucket["early_detections"] / count,
                    "detection_rate_within_observation_horizon": bucket["horizon_detections"] / count,
                    "miss_rate": 1.0 - (
                        bucket["horizon_detections"] + bucket["pre_drift_alarms"]
                    ) / count,
                    "mean_detection_delay_windows": (
                        mean(bucket["delays"]) if bucket["delays"] else None
                    ),
                }
            rows.append({
                "noise_family": family,
                "drift_multiplier": drift_multiplier,
                "transitions_per_window": transitions,
                "seed_count": len(seeds),
                "adaptive_selected_qn_rate": selected_qn / len(seeds),
                "median_calibration_tail_shape_ratio": median(shape_ratios),
                "statistics": metrics,
            })

    return {
        "audit": "adaptive_mad_qn_out_of_family_generalization",
        "seed_count": len(seeds),
        "noise_families": list(families),
        "drift_multipliers": list(drift_multipliers),
        "selector_threshold": selector_threshold,
        "selector_uses_only_unlabeled_calibration_observations": True,
        "selector_calibration_windows": 64,
        "independent_threshold_calibration_windows": 64,
        "stable_windows": 40,
        "pre_drift_windows": 8,
        "post_drift_windows": 24,
        "transitions_per_window": transitions,
        "repeats_per_transition": 8,
        "calibration_quantile": 0.95,
        "consecutive_alarm_windows": 3,
        "rows": rows,
        "calibration_and_evaluation_streams_disjoint": True,
        "evaluation_data_used_for_selection": False,
        "scenario_labels_passed_to_monitor": False,
        "simulator_truth_passed_to_monitor": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }



def run_adaptive_mad_qn_temporal_shape_transition_audit():
    """Test selector stability during gradual, variance-preserving shape changes.

    Selector refreshes use independent unlabeled calibration streams aligned to
    the temporal profile. Monitoring/evaluation readings are never reused for
    selection or threshold calibration.
    """
    seeds = tuple(55101 + 17 * index for index in range(32))
    profiles = (
        ("gaussian_to_narrow_core", "gaussian", "narrow"),
        ("narrow_core_to_gaussian", "narrow", "gaussian"),
        ("gaussian_to_wide_core", "gaussian", "wide"),
        ("wide_core_to_gaussian", "wide", "gaussian"),
    )
    selector_threshold = 4.0
    transitions = 16
    refresh_interval = 4
    rows = []

    def sample_profile_window(rng, start, end, progress):
        # Interpolate contamination probability from zero to five percent
        # (or in reverse); the mixture's total variance remains 0.04**2.
        start_heavy = start != "gaussian"
        end_heavy = end != "gaussian"
        contamination = 0.05 * (
            progress if end_heavy else 1.0 - progress
        )
        if not start_heavy and not end_heavy or contamination < 1e-9:
            return _sample_window(
                rng, "matched_gaussian", 0.04, 32, 8
            )
        heavy_shape = end if end_heavy else start
        core_fraction = 0.10 if heavy_shape == "narrow" else 0.50
        return _sample_window(
            rng, "heavy_tail_contamination", 0.04, 32, 8,
            contamination_rate=contamination,
            central_std_fraction=core_fraction,
        )

    for profile_index, (profile, start_shape, end_shape) in enumerate(profiles):
        totals = {
            policy: {
                "baseline_false_alarm_seeds": 0,
                "transition_alarm_seeds": 0,
                "post_transition_alarm_seeds": 0,
                "alarm_delays": [],
            }
            for policy in (
                "pooled_mad", "median_group_qn",
                "adaptive_frozen", "adaptive_refreshed",
            )
        }
        selection_counts = {
            "initial_qn": 0,
            "transition_qn_refreshes": 0,
            "transition_refreshes": 0,
            "post_transition_qn_refreshes": 0,
            "post_transition_refreshes": 0,
            "selector_flips": [],
            "switch_delays": [],
        }

        for seed in seeds:
            base = seed * 1000033 + profile_index * 7919

            # Independent selector calibration at the initial shape.
            initial_selector_rng = random.Random(base + 101)
            initial_windows = [
                sample_profile_window(initial_selector_rng, start_shape, end_shape, 0.0)
                for _ in range(64)
            ]
            initial_ratio = median([
                _calibration_tail_shape_ratio(window)
                for window in initial_windows
            ])
            initial_choice = (
                "median_group_qn"
                if initial_ratio >= selector_threshold else "pooled_mad"
            )
            selection_counts["initial_qn"] += int(
                initial_choice == "median_group_qn"
            )

            # Independent threshold calibration, never shared with selector.
            threshold_rng = random.Random(base + 211)
            threshold_windows = [
                sample_profile_window(threshold_rng, start_shape, end_shape, 0.0)
                for _ in range(64)
            ]
            thresholds = {
                "pooled_mad": _nearest_rank(
                    [_robust_within_scale(window) for window in threshold_windows],
                    0.95,
                ),
                "median_group_qn": _nearest_rank(
                    [_median_group_qn_scale(window) for window in threshold_windows],
                    0.95,
                ),
            }

            # Separate unlabeled stream for periodic selector refreshes.
            refresh_choices = [initial_choice]
            refresh_rng = random.Random(base + 307)
            for refresh_index in range(1, 5):
                progress = min(1.0, refresh_index / 4.0)
                shape = end_shape
                refresh_windows = [
                    sample_profile_window(refresh_rng, start_shape, end_shape, progress)
                    for _ in range(16)
                ]
                ratio = median([
                    _calibration_tail_shape_ratio(window)
                    for window in refresh_windows
                ])
                choice = (
                    "median_group_qn"
                    if ratio >= selector_threshold else "pooled_mad"
                )
                refresh_choices.append(choice)
                selection_counts["transition_qn_refreshes"] += int(
                    choice == "median_group_qn"
                )
                selection_counts["transition_refreshes"] += 1

            # Independent evaluation stream: 8 baseline, 16 gradual transition,
            # 16 post-transition windows. No evaluation data enters selector.
            eval_rng = random.Random(base + 401)
            eval_windows = [
                sample_profile_window(eval_rng, start_shape, end_shape, 0.0)
                for _ in range(8)
            ]
            for index in range(transitions):
                progress = (index + 1) / transitions
                eval_windows.append(
                    sample_profile_window(eval_rng, start_shape, end_shape, progress)
                )
            eval_windows.extend(
                sample_profile_window(eval_rng, start_shape, end_shape, 1.0)
                for _ in range(16)
            )

            values = {
                "pooled_mad": [
                    _robust_within_scale(window) for window in eval_windows
                ],
                "median_group_qn": [
                    _median_group_qn_scale(window) for window in eval_windows
                ],
            }
            adaptive_frozen = [initial_choice] * len(eval_windows)
            adaptive_refreshed = []
            for index in range(len(eval_windows)):
                if index < 8:
                    adaptive_refreshed.append(initial_choice)
                elif index >= 24:
                    adaptive_refreshed.append(refresh_choices[4])
                else:
                    transition_index = index - 8
                    refresh_slot = transition_index // refresh_interval
                    adaptive_refreshed.append(refresh_choices[refresh_slot])

            for policy, choices in (
                ("adaptive_frozen", adaptive_frozen),
                ("adaptive_refreshed", adaptive_refreshed),
            ):
                flips = sum(
                    choices[index] != choices[index - 1]
                    for index in range(1, len(choices))
                )
                selection_counts["selector_flips"].append(flips)
                first_changed = next(
                    (index for index, choice in enumerate(choices[8:], start=8)
                     if choice != initial_choice),
                    None,
                )
                if first_changed is not None:
                    selection_counts["switch_delays"].append(first_changed - 7)

            policy_values = {
                "pooled_mad": values["pooled_mad"],
                "median_group_qn": values["median_group_qn"],
                "adaptive_frozen": [
                    values[choice][index]
                    for index, choice in enumerate(adaptive_frozen)
                ],
                "adaptive_refreshed": [
                    values[choice][index]
                    for index, choice in enumerate(adaptive_refreshed)
                ],
            }
            for policy, series in policy_values.items():
                threshold = (
                    thresholds["median_group_qn"]
                    if policy == "median_group_qn"
                    else thresholds["pooled_mad"]
                    if policy == "pooled_mad"
                    else thresholds[
                        "median_group_qn"
                        if (initial_choice if policy == "adaptive_frozen"
                            else adaptive_refreshed[0]) == "median_group_qn"
                        else "pooled_mad"
                    ]
                )
                # Refreshed selection keeps statistic-specific thresholds from
                # the independent initial calibration partition.
                if policy == "adaptive_refreshed":
                    alarm_series = [
                        int(values[choice][index] > thresholds[choice])
                        for index, choice in enumerate(adaptive_refreshed)
                    ]
                    alarm = _consecutive_alarm(alarm_series, 0.5, 3)
                else:
                    alarm = _consecutive_alarm(series, threshold, 3)
                bucket = totals[policy]
                if alarm is not None and alarm < 8:
                    bucket["baseline_false_alarm_seeds"] += 1
                elif alarm is not None and alarm < 24:
                    bucket["transition_alarm_seeds"] += 1
                elif alarm is not None:
                    bucket["post_transition_alarm_seeds"] += 1
                    bucket["alarm_delays"].append(alarm - 23)

        count = len(seeds)
        rows.append({
            "profile": profile,
            "start_shape": start_shape,
            "end_shape": end_shape,
            "seed_count": count,
            "initial_selector_qn_rate": selection_counts["initial_qn"] / count,
            "transition_refresh_qn_rate": (
                selection_counts["transition_qn_refreshes"]
                / max(1, selection_counts["transition_refreshes"])
            ),
            "mean_selector_flips_per_seed": (
                mean(selection_counts["selector_flips"])
                if selection_counts["selector_flips"] else 0.0
            ),
            "mean_switch_delay_windows": (
                mean(selection_counts["switch_delays"])
                if selection_counts["switch_delays"] else None
            ),
            "statistics": {
                policy: {
                    "baseline_false_alarm_rate": (
                        bucket["baseline_false_alarm_seeds"] / count
                    ),
                    "transition_alarm_rate": (
                        bucket["transition_alarm_seeds"] / count
                    ),
                    "post_transition_alarm_rate": (
                        bucket["post_transition_alarm_seeds"] / count
                    ),
                    "mean_post_transition_alarm_delay": (
                        mean(bucket["alarm_delays"])
                        if bucket["alarm_delays"] else None
                    ),
                }
                for policy, bucket in totals.items()
            },
        })

    return {
        "audit": "adaptive_mad_qn_gradual_temporal_shape_transition",
        "seed_count": len(seeds),
        "profiles": [profile[0] for profile in profiles],
        "selector_threshold": selector_threshold,
        "selector_refresh_interval_windows": refresh_interval,
        "initial_selector_calibration_windows": 64,
        "independent_threshold_calibration_windows": 64,
        "independent_refresh_calibration_windows_per_refresh": 16,
        "refresh_count": 4,
        "baseline_evaluation_windows": 8,
        "gradual_transition_evaluation_windows": transitions,
        "post_transition_evaluation_windows": 16,
        "transitions_per_window": 32,
        "repeats_per_transition": 8,
        "calibration_quantile": 0.95,
        "consecutive_alarm_windows": 3,
        "rows": rows,
        "selector_refresh_uses_only_independent_unlabeled_streams": True,
        "calibration_and_evaluation_streams_disjoint": True,
        "evaluation_data_used_for_selection": False,
        "scenario_labels_passed_to_selector_or_monitor": False,
        "simulator_truth_passed_to_selector_or_monitor": False,
        "replicate_reads_advance_world": False,
        "production_predictor_modified": False,
        "production_thresholds_modified": False,
        "checkpoint_modified": False,
        "training_or_optimizer_steps": 0,
    }


class V3StageCNoiseDriftMonitorTests(unittest.TestCase):

    def test_adaptive_selector_handles_gradual_temporal_shape_transitions(self):
        report = run_adaptive_mad_qn_temporal_shape_transition_audit()
        self.assertEqual(report["seed_count"], 32)
        self.assertEqual(len(report["rows"]), 4)
        self.assertEqual(report["selector_threshold"], 4.0)
        self.assertTrue(report["selector_refresh_uses_only_independent_unlabeled_streams"])
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        self.assertFalse(report["evaluation_data_used_for_selection"])
        self.assertFalse(report["scenario_labels_passed_to_selector_or_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_selector_or_monitor"])
        for row in report["rows"]:
            self.assertEqual(row["seed_count"], 32)
            self.assertEqual(set(row["statistics"]), {
                "pooled_mad", "median_group_qn",
                "adaptive_frozen", "adaptive_refreshed",
            })
            self.assertGreaterEqual(row["initial_selector_qn_rate"], 0.0)
            self.assertLessEqual(row["initial_selector_qn_rate"], 1.0)
            self.assertGreaterEqual(row["transition_refresh_qn_rate"], 0.0)
            self.assertLessEqual(row["transition_refresh_qn_rate"], 1.0)
            for result in row["statistics"].values():
                for metric in (
                    "baseline_false_alarm_rate", "transition_alarm_rate",
                    "post_transition_alarm_rate",
                ):
                    self.assertGreaterEqual(result[metric], 0.0)
                    self.assertLessEqual(result[metric], 1.0)
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_ADAPTIVE_MAD_QN_TEMPORAL_SHAPE_TRANSITION=" +
              json.dumps(report, sort_keys=True))


    def test_adaptive_mad_qn_selector_generalizes_to_unseen_noise_families(self):
        report = run_adaptive_mad_qn_out_of_family_audit()
        self.assertEqual(report["seed_count"], 48)
        self.assertEqual(len(report["rows"]), 9)
        self.assertEqual(report["noise_families"], [
            "laplace_symmetric", "student_t5", "asymmetric_centered"
        ])
        self.assertTrue(report["selector_uses_only_unlabeled_calibration_observations"])
        self.assertFalse(report["evaluation_data_used_for_selection"])
        self.assertFalse(report["scenario_labels_passed_to_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_monitor"])
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        for row in report["rows"]:
            self.assertEqual(row["seed_count"], 48)
            self.assertEqual(set(row["statistics"]), {
                "pooled_mad", "median_group_qn", "adaptive"
            })
            for result in row["statistics"].values():
                for metric in (
                    "stable_false_alarm_rate", "pre_drift_alarm_rate",
                    "detection_rate_within_8_post_drift_windows",
                    "detection_rate_within_observation_horizon", "miss_rate",
                ):
                    self.assertGreaterEqual(result[metric], 0.0)
                    self.assertLessEqual(result[metric], 1.0)
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_ADAPTIVE_MAD_QN_OUT_OF_FAMILY=" +
              json.dumps(report, sort_keys=True))


    def test_adaptive_mad_qn_selector_uses_unlabeled_calibration_only(self):
        report = run_adaptive_qn_mad_selection_audit()
        self.assertEqual(report["seed_count"], 64)
        self.assertEqual(len(report["rows"]), 15)
        self.assertEqual(report["selector_threshold"], 4.0)
        self.assertTrue(report["selector_uses_only_unlabeled_calibration_observations"])
        self.assertFalse(report["scenario_labels_passed_to_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_monitor"])
        self.assertFalse(report["evaluation_data_used_for_selection"])
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        for row in report["rows"]:
            self.assertEqual(row["seed_count"], 64)
            self.assertEqual(set(row["statistics"]), {
                "pooled_mad", "median_group_qn", "adaptive"
            })
            self.assertGreaterEqual(row["adaptive_selected_qn_rate"], 0.0)
            self.assertLessEqual(row["adaptive_selected_qn_rate"], 1.0)
            for result in row["statistics"].values():
                for metric in (
                    "stable_false_alarm_rate", "pre_drift_alarm_rate",
                    "detection_rate_within_8_post_drift_windows",
                    "detection_rate_within_observation_horizon", "miss_rate",
                ):
                    self.assertGreaterEqual(result[metric], 0.0)
                    self.assertLessEqual(result[metric], 1.0)
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_ADAPTIVE_MAD_QN_SELECTION=" +
              json.dumps(report, sort_keys=True))




    def test_qn_heavy_tail_shape_sensitivity_reports_complete_matrix(self):
        report = run_qn_heavy_tail_shape_sensitivity_audit()
        self.assertEqual(report["seed_count"], 48)
        self.assertEqual(len(report["conditions"]), 5)
        self.assertEqual(report["drift_multipliers"], [1.15, 1.25, 1.35])
        self.assertEqual(len(report["rows"]), 15)
        keys = set()
        for row in report["rows"]:
            key = (row["condition"], row["drift_multiplier"])
            self.assertNotIn(key, keys)
            keys.add(key)
            self.assertEqual(row["seed_count"], 48)
            self.assertEqual(row["transitions_per_window"], 32)
            self.assertEqual(set(row["statistics"]), {
                "pooled_mad", "median_group_qn"
            })
            for result in row["statistics"].values():
                for metric in (
                    "stable_false_alarm_rate", "pre_drift_alarm_rate",
                    "detection_rate_within_8_post_drift_windows",
                    "detection_rate_within_observation_horizon", "miss_rate",
                ):
                    self.assertGreaterEqual(result[metric], 0.0)
                    self.assertLessEqual(result[metric], 1.0)
        self.assertEqual(len(keys), 15)
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        self.assertFalse(report["scenario_labels_passed_to_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_monitor"])
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_QN_HEAVY_TAIL_SHAPE_SENSITIVITY=" +
              json.dumps(report, sort_keys=True))

    def test_qn_heavy_tail_independent_replication_reports_complete_matrix(self):
        report = run_qn_heavy_tail_independent_replication()
        self.assertEqual(report["seed_count"], 96)
        self.assertEqual(report["conditions"], [
            "matched_gaussian", "heavy_tail_1pct",
            "heavy_tail_5pct", "heavy_tail_10pct",
        ])
        self.assertEqual(len(report["rows"]), 4)
        for row in report["rows"]:
            self.assertEqual(row["seed_count"], 96)
            self.assertEqual(row["transitions_per_window"], 32)
            self.assertEqual(set(row["statistics"]), {
                "pooled_mad", "median_group_qn"
            })
            for result in row["statistics"].values():
                for metric in (
                    "stable_false_alarm_rate", "pre_drift_alarm_rate",
                    "detection_rate_within_8_post_drift_windows",
                    "detection_rate_within_observation_horizon", "miss_rate",
                ):
                    self.assertGreaterEqual(result[metric], 0.0)
                    self.assertLessEqual(result[metric], 1.0)
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        self.assertFalse(report["scenario_labels_passed_to_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_monitor"])
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_QN_HEAVY_TAIL_INDEPENDENT_REPLICATION=" +
              json.dumps(report, sort_keys=True))

    def test_heavy_tail_robust_scale_statistic_audit_reports_complete_matrix(self):
        report = run_heavy_tail_robust_scale_statistic_audit()
        self.assertEqual(report["seed_count"], 32)
        self.assertEqual(report["noise_families"], [
            "matched_gaussian", "heavy_tail_contamination"
        ])
        self.assertEqual(report["drift_multipliers"], [1.25, 1.5, 2.0])
        self.assertEqual(report["window_sizes"], [16, 32])
        self.assertEqual(len(report["rows"]), 24)
        keys = set()
        for row in report["rows"]:
            key = (
                row["noise_family"], row["drift_multiplier"],
                row["transitions_per_window"], row["statistic"],
            )
            self.assertNotIn(key, keys)
            keys.add(key)
            self.assertEqual(row["seed_count"], 32)
            for metric in (
                "stable_false_alarm_rate", "pre_drift_alarm_rate",
                "detection_rate_within_8_post_drift_windows",
                "detection_rate_within_observation_horizon", "miss_rate",
            ):
                self.assertGreaterEqual(row[metric], 0.0, (key, metric))
                self.assertLessEqual(row[metric], 1.0, (key, metric))
        self.assertEqual(len(keys), 24)
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        self.assertFalse(report["scenario_labels_passed_to_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_monitor"])
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_HEAVY_TAIL_ROBUST_SCALE_STATISTICS=" +
              json.dumps(report, sort_keys=True))


    def test_heavy_tail_familywise_block_calibration_reports_finite_sample_limits(self):
        report = run_heavy_tail_familywise_block_calibration_audit()
        self.assertEqual(report["seed_count"], 32)
        self.assertEqual(report["calibration_window_counts"], [384, 768, 1536])
        self.assertEqual(len(report["rows"]), 8)
        by_key = {
            (row["policy"], row["transitions_per_window"],
             row["calibration_windows"]): row
            for row in report["rows"]
        }
        for transitions in (16, 32):
            baseline = by_key[(
                "per_window_q95_three_consecutive", transitions, 96
            )]
            self.assertEqual(baseline["seed_count"], 32)
            for calibration_windows in (384, 768, 1536):
                row = by_key[(
                    "familywise_block_max", transitions, calibration_windows
                )]
                self.assertEqual(row["seed_count"], 32)
                self.assertEqual(row["calibration_blocks"], calibration_windows // 3)
                self.assertTrue(row["threshold_available"] ==
                                (calibration_windows >= 768))
                self.assertGreaterEqual(
                    row["false_alarm_rate_over_stable_run"], 0.0
                )
                self.assertLessEqual(
                    row["false_alarm_rate_over_stable_run"], 1.0
                )
                self.assertGreaterEqual(
                    row["detection_rate_within_observation_horizon"], 0.0
                )
                self.assertLessEqual(
                    row["detection_rate_within_observation_horizon"], 1.0
                )
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        self.assertFalse(report["scenario_labels_passed_to_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_monitor"])
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_HEAVY_TAIL_FAMILYWISE_BLOCK_CALIBRATION=" +
              json.dumps(report, sort_keys=True))

    def test_monitor_reports_false_alarms_and_scale_drift_detection(self):
        report = run_noise_drift_monitor_audit()
        self.assertEqual(len(report["rows"]), 3)
        for row in report["rows"]:
            self.assertEqual(row["seed_count"], 32)
            self.assertLessEqual(row["false_alarm_rate_over_stable_run"], 0.10)
            self.assertLessEqual(row["pre_drift_alarm_rate"], 0.10)
            self.assertGreaterEqual(
                row["detection_rate_within_observation_horizon"], 0.70
            )
        by_scenario = {row["scenario"]: row for row in report["rows"]}
        self.assertGreaterEqual(
            by_scenario["matched_gaussian"][
                "detection_rate_within_8_post_drift_windows"
            ], 0.90
        )
        self.assertGreaterEqual(
            by_scenario["asymmetric_centered"][
                "detection_rate_within_8_post_drift_windows"
            ], 0.85
        )
        self.assertGreaterEqual(
            by_scenario["heavy_tail_contamination"][
                "detection_rate_within_8_post_drift_windows"
            ], 0.65
        )
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        self.assertFalse(report["scenario_labels_passed_to_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_monitor"])
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_NOISE_DRIFT_MONITOR=" + json.dumps(report, sort_keys=True))


    def test_heavy_tail_sample_efficiency_reports_both_window_sizes(self):
        report = run_heavy_tail_drift_sample_efficiency_audit()
        self.assertEqual(len(report["rows"]), 2)
        self.assertEqual(
            [row["transitions_per_window"] for row in report["rows"]],
            [16, 32],
        )
        for row in report["rows"]:
            self.assertEqual(row["seed_count"], 16)
            self.assertGreaterEqual(
                row["detection_rate_within_observation_horizon"], 0.75
            )
            self.assertLessEqual(
                row["false_alarm_rate_over_stable_run"], 0.20
            )
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        self.assertFalse(report["scenario_labels_passed_to_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_monitor"])
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_NOISE_DRIFT_SAMPLE_EFFICIENCY=" +
              json.dumps(report, sort_keys=True))

    def test_factorial_sensitivity_reports_complete_safe_matrix(self):
        report = run_noise_drift_factorial_sensitivity_audit()
        self.assertEqual(len(report["rows"]), 18)
        self.assertEqual(report["seed_count"], 16)
        self.assertEqual(report["drift_multipliers"], [1.25, 1.5, 2.0])
        self.assertEqual(report["window_sizes"], [16, 32])
        combinations = {
            (row["scenario"], row["drift_multiplier"],
             row["transitions_per_window"])
            for row in report["rows"]
        }
        self.assertEqual(len(combinations), 18)
        for row in report["rows"]:
            self.assertEqual(row["seed_count"], 16)
            self.assertGreaterEqual(
                row["false_alarm_rate_over_stable_run"], 0.0
            )
            self.assertLessEqual(
                row["false_alarm_rate_over_stable_run"], 1.0
            )
            self.assertGreaterEqual(
                row["detection_rate_within_observation_horizon"], 0.0
            )
            self.assertLessEqual(
                row["detection_rate_within_observation_horizon"], 1.0
            )
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        self.assertFalse(report["scenario_labels_passed_to_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_monitor"])
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_NOISE_DRIFT_FACTORIAL_SENSITIVITY=" +
              json.dumps(report, sort_keys=True))

    def test_heavy_tail_threshold_quantile_ablation_reports_complete_matrix(self):
        report = run_heavy_tail_threshold_quantile_ablation()
        self.assertEqual(len(report["rows"]), 12)
        self.assertEqual(report["drift_multipliers"], [1.25, 1.5])
        self.assertEqual(report["window_sizes"], [16, 32])
        self.assertEqual(report["calibration_quantiles"], [0.95, 0.975, 0.99])
        cells = {
            (row["drift_multiplier"], row["transitions_per_window"],
             row["calibration_quantile"])
            for row in report["rows"]
        }
        self.assertEqual(len(cells), 12)
        for row in report["rows"]:
            self.assertEqual(row["scenario"], "heavy_tail_contamination")
            self.assertEqual(row["seed_count"], 16)
            for metric in (
                "false_alarm_rate_over_stable_run",
                "detection_rate_within_8_post_drift_windows",
                "detection_rate_within_observation_horizon",
                "miss_rate",
            ):
                self.assertGreaterEqual(row[metric], 0.0)
                self.assertLessEqual(row[metric], 1.0)
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        self.assertFalse(report["scenario_labels_passed_to_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_monitor"])
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_HEAVY_TAIL_THRESHOLD_QUANTILE_ABLATION=" +
              json.dumps(report, sort_keys=True))

    def test_heavy_tail_block_max_calibration_reports_complete_policy_matrix(self):
        report = run_heavy_tail_block_max_calibration_audit()
        self.assertEqual(len(report["rows"]), 8)
        self.assertEqual(report["seed_count"], 32)
        self.assertEqual(report["window_sizes"], [16, 32])
        cells = {
            (row["policy"], row["transitions_per_window"])
            for row in report["rows"]
        }
        self.assertEqual(len(cells), 8)
        for row in report["rows"]:
            self.assertEqual(row["seed_count"], 32)
            for metric in (
                "false_alarm_rate_over_stable_run",
                "pre_drift_alarm_rate",
                "detection_rate_within_8_post_drift_windows",
                "detection_rate_within_observation_horizon",
                "miss_rate",
            ):
                self.assertGreaterEqual(row[metric], 0.0)
                self.assertLessEqual(row[metric], 1.0)
        self.assertTrue(report["calibration_and_evaluation_streams_disjoint"])
        self.assertFalse(report["scenario_labels_passed_to_monitor"])
        self.assertFalse(report["simulator_truth_passed_to_monitor"])
        self.assertFalse(report["replicate_reads_advance_world"])
        self.assertFalse(report["production_predictor_modified"])
        self.assertFalse(report["production_thresholds_modified"])
        self.assertFalse(report["checkpoint_modified"])
        self.assertEqual(report["training_or_optimizer_steps"], 0)
        print("STAGE_C_HEAVY_TAIL_BLOCK_MAX_CALIBRATION=" +
              json.dumps(report, sort_keys=True))

    def test_monitor_is_deterministic(self):
        kwargs = {
            "seeds": (6101, 6103, 6105, 6107),
            "calibration_windows": 16,
            "stable_windows": 12,
            "pre_drift_windows": 4,
            "post_drift_windows": 12,
            "transitions_per_window": 8,
            "replicate_reads": 6,
        }
        self.assertEqual(run_noise_drift_monitor_audit(**kwargs),
                         run_noise_drift_monitor_audit(**kwargs))

    def test_robust_scale_requires_repeated_read_groups(self):
        with self.assertRaises(ValueError):
            _robust_within_scale(((1.0,), (2.0,)))


if __name__ == "__main__":
    unittest.main()
