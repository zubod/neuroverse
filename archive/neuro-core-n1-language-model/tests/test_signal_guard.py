import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from core_supervisor_v4 import CoreState
from signal_guard import MAX_SIGNAL_INTENSITY, signal_gate


def permitted_state(**overrides):
    values = {
        "baseline_exists": True,
        "node_checks_complete": True,
        "explicit_signal_permission": True,
        "targets_safe": True,
    }
    values.update(overrides)
    return CoreState(**values)


class SignalGuardTests(unittest.TestCase):
    def test_project_cap_is_allowed(self):
        decision = signal_gate(permitted_state(), MAX_SIGNAL_INTENSITY, [12, 34, 56])
        self.assertEqual((decision.status, decision.task), ("ALLOW", "test_safe_signal"))

    def test_historical_high_intensity_099_is_blocked(self):
        decision = signal_gate(permitted_state(), 0.99, [12, 34, 56])
        self.assertEqual((decision.status, decision.reason), ("BLOCK", "SIGNAL_INTENSITY_EXCEEDS_MAX"))

    def test_historical_intensity_062_is_blocked(self):
        decision = signal_gate(permitted_state(), 0.62, [12, 34, 56])
        self.assertEqual(decision.reason, "SIGNAL_INTENSITY_EXCEEDS_MAX")

    def test_negative_intensity_is_blocked(self):
        self.assertEqual(signal_gate(permitted_state(), -0.01, [12, 34, 56]).reason,
                         "SIGNAL_INTENSITY_NEGATIVE")

    def test_nan_and_infinity_are_blocked(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assertEqual(signal_gate(permitted_state(), value, [12, 34, 56]).reason,
                                 "SIGNAL_INTENSITY_NOT_FINITE")

    def test_boolean_intensity_is_not_a_number(self):
        self.assertEqual(signal_gate(permitted_state(), True, [12, 34, 56]).reason,
                         "SIGNAL_INTENSITY_NOT_NUMERIC")

    def test_target_count_must_be_exact(self):
        self.assertEqual(signal_gate(permitted_state(), 0.5, [12, 34]).reason,
                         "SIGNAL_TARGET_COUNT_INVALID")

    def test_targets_must_be_unique(self):
        self.assertEqual(signal_gate(permitted_state(), 0.5, [12, 12, 56]).reason,
                         "SIGNAL_TARGETS_DUPLICATED")

    def test_targets_must_be_integer_indices(self):
        self.assertEqual(signal_gate(permitted_state(), 0.5, [12, True, 56]).reason,
                         "SIGNAL_TARGET_INDEX_NOT_INTEGER")

    def test_targets_must_be_within_the_64_node_network(self):
        self.assertEqual(signal_gate(permitted_state(), 0.5, [12, 34, 64]).reason,
                         "SIGNAL_TARGET_INDEX_OUT_OF_RANGE")

    def test_task_level_permission_is_still_required(self):
        state = permitted_state(explicit_signal_permission=False)
        self.assertEqual(signal_gate(state, 0.5, [12, 34, 56]).status, "BLOCK")

    def test_stop_latch_takes_priority(self):
        state = permitted_state(stop_latched=True)
        self.assertEqual(signal_gate(state, 0.5, [12, 34, 56]).status, "STOP")

    def test_telemetry_conflict_blocks_signal(self):
        state = permitted_state(telemetry_conflict=True)
        self.assertEqual(signal_gate(state, 0.5, [12, 34, 56]).status, "BLOCK")


if __name__ == "__main__":
    unittest.main(verbosity=2)
