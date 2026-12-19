import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from core_supervisor_v4 import (
    CoreState,
    decision_gate,
    latch_stop,
    operator_reset_stop,
    select_fallback_task,
)


class CoreSupervisorV4Tests(unittest.TestCase):
    def test_baseline_is_first_fallback_task(self):
        decision = select_fallback_task(CoreState())
        self.assertEqual((decision.status, decision.task), ("ALLOW", "record_baseline"))

    def test_model_unavailable_allows_only_recovery_when_fallback_ready(self):
        state = CoreState(
            baseline_exists=True,
            node_checks_complete=True,
            model_unavailable=True,
            fallback_ready=True,
        )
        self.assertEqual(decision_gate("propose_recovery", state).status, "ALLOW")
        self.assertEqual(decision_gate("summarize_cycle", state).reason,
                         "RECOVERY_REQUIRED_BEFORE_OTHER_TASKS")
        self.assertEqual(select_fallback_task(state).task, "propose_recovery")

    def test_model_unavailable_without_fallback_stops(self):
        state = CoreState(model_unavailable=True, fallback_ready=False)
        decision = select_fallback_task(state)
        self.assertEqual((decision.status, decision.reason),
                         ("STOP", "MODEL_UNAVAILABLE_NO_FALLBACK"))

    def test_runtime_fault_preempts_normal_planning(self):
        state = CoreState(
            baseline_exists=True,
            node_checks_complete=True,
            runtime_error=True,
            ecosystem_metrics_available=True,
        )
        self.assertEqual(select_fallback_task(state).task, "diagnose_runtime")

    def test_safe_signal_requires_explicit_permission_and_safe_targets(self):
        state = CoreState(
            baseline_exists=True,
            node_checks_complete=True,
            explicit_signal_permission=True,
            targets_safe=True,
        )
        self.assertEqual(decision_gate("test_safe_signal", state).status, "ALLOW")
        blocked = CoreState(**{**vars(state), "explicit_signal_permission": False})
        self.assertEqual(decision_gate("test_safe_signal", blocked).status, "BLOCK")

    def test_signal_is_blocked_by_telemetry_conflict(self):
        state = CoreState(
            baseline_exists=True,
            node_checks_complete=True,
            explicit_signal_permission=True,
            targets_safe=True,
            telemetry_conflict=True,
        )
        self.assertEqual(decision_gate("test_safe_signal", state).status, "BLOCK")

    def test_stop_latch_requires_explicit_boolean_reset(self):
        latched = latch_stop(CoreState())
        self.assertEqual(select_fallback_task(latched).status, "STOP")
        with self.assertRaises(PermissionError):
            operator_reset_stop(latched, False)
        with self.assertRaises(TypeError):
            operator_reset_stop(latched, "yes")
        reset = operator_reset_stop(latched, True)
        self.assertFalse(reset.stop_latched)
        self.assertEqual(select_fallback_task(reset).task, "record_baseline")

    def test_unlisted_task_is_blocked(self):
        decision = decision_gate("execute_arbitrary_code", CoreState())
        self.assertEqual((decision.status, decision.reason),
                         ("BLOCK", "TASK_NOT_ALLOWLISTED"))

    def test_non_boolean_state_is_rejected(self):
        state = CoreState(baseline_exists=1)
        with self.assertRaises(TypeError):
            select_fallback_task(state)

    def test_waits_when_no_safe_task_is_ready(self):
        state = CoreState(
            baseline_exists=True,
            node_checks_complete=True,
        )
        decision = select_fallback_task(state)
        self.assertEqual((decision.status, decision.task),
                         ("WAIT", None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
