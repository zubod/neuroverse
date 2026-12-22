"""Parameter-level safety gate for NEURO CORE signal experiments.

The task supervisor authorizes whether test_safe_signal may run. This module
adds a second, deterministic gate for the actual intensity and node indices.
It fails closed and never silently clamps an unsafe model proposal.
"""
import math

from core_supervisor_v4 import CoreState, Decision, decision_gate

MAX_SIGNAL_INTENSITY = 0.51
DEFAULT_NODE_COUNT = 64
DEFAULT_TARGET_COUNT = 3


def _validate_policy(max_intensity, node_count, target_count):
    if isinstance(max_intensity, bool) or not isinstance(max_intensity, (int, float)):
        raise ValueError("max_intensity must be a finite number in (0, 1]")
    if not math.isfinite(float(max_intensity)) or not 0 < float(max_intensity) <= 1:
        raise ValueError("max_intensity must be a finite number in (0, 1]")
    if type(node_count) is not int or node_count < 1:
        raise ValueError("node_count must be a positive integer")
    if type(target_count) is not int or target_count < 1:
        raise ValueError("target_count must be a positive integer")


def signal_gate(
    state: CoreState,
    intensity,
    targets,
    *,
    max_intensity=MAX_SIGNAL_INTENSITY,
    node_count=DEFAULT_NODE_COUNT,
    target_count=DEFAULT_TARGET_COUNT,
) -> Decision:
    """Authorize a signal only after task-level and parameter-level checks."""
    _validate_policy(max_intensity, node_count, target_count)

    task_decision = decision_gate("test_safe_signal", state)
    if task_decision.status != "ALLOW":
        return task_decision

    if isinstance(intensity, bool) or not isinstance(intensity, (int, float)):
        return Decision("BLOCK", None, "SIGNAL_INTENSITY_NOT_NUMERIC")
    numeric_intensity = float(intensity)
    if not math.isfinite(numeric_intensity):
        return Decision("BLOCK", None, "SIGNAL_INTENSITY_NOT_FINITE")
    if numeric_intensity < 0:
        return Decision("BLOCK", None, "SIGNAL_INTENSITY_NEGATIVE")
    if numeric_intensity > float(max_intensity):
        return Decision("BLOCK", None, "SIGNAL_INTENSITY_EXCEEDS_MAX")

    if not isinstance(targets, (list, tuple)):
        return Decision("BLOCK", None, "SIGNAL_TARGETS_NOT_SEQUENCE")
    if len(targets) != target_count:
        return Decision("BLOCK", None, "SIGNAL_TARGET_COUNT_INVALID")
    if any(type(target) is not int for target in targets):
        return Decision("BLOCK", None, "SIGNAL_TARGET_INDEX_NOT_INTEGER")
    if len(set(targets)) != len(targets):
        return Decision("BLOCK", None, "SIGNAL_TARGETS_DUPLICATED")
    if any(target < 0 or target >= node_count for target in targets):
        return Decision("BLOCK", None, "SIGNAL_TARGET_INDEX_OUT_OF_RANGE")

    return Decision("ALLOW", "test_safe_signal", "SIGNAL_PARAMETERS_VALIDATED")
