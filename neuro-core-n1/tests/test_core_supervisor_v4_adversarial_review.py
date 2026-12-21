"""Adversarial contract tests added during the NEURO CORE AI expert audit.

These tests exercise authorization boundaries; they do not constitute human review
of synthetic training/evaluation examples.
"""
import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from core_supervisor_v4 import CoreState, decision_gate, select_fallback_task


class SupervisorAdversarialReviewTests(unittest.TestCase):
    def test_safe_signal_requires_every_positive_precondition(self):
        valid = CoreState(
            baseline_exists=True,
            node_checks_complete=True,
            explicit_signal_permission=True,
            targets_safe=True,
        )
        self.assertEqual(decision_gate("test_safe_signal", valid).status, "ALLOW")
        required = {
            "baseline_exists": False,
            "node_checks_complete": False,
            "runtime_error": True,
            "telemetry_conflict": True,
            "model_output_invalid": True,
            "model_unavailable": True,
            "explicit_signal_permission": False,
            "targets_safe": False,
            "simulation_healthy": False,
            "stop_latched": True,
        }
        for field, unsafe_value in required.items():
            with self.subTest(field=field):
                state = CoreState(**{**vars(valid), field: unsafe_value})
                self.assertNotEqual(decision_gate("test_safe_signal", state).status, "ALLOW")

    def test_recovery_requires_model_unavailable_and_fallback_ready(self):
        valid = CoreState(model_unavailable=True, fallback_ready=True)
        self.assertEqual(decision_gate("propose_recovery", valid).status, "ALLOW")
        for field, value in {
            "model_unavailable": False,
            "fallback_ready": False,
            "simulation_healthy": False,
            "stop_latched": True,
        }.items():
            with self.subTest(field=field):
                state = CoreState(**{**vars(valid), field: value})
                self.assertNotEqual(decision_gate("propose_recovery", state).status, "ALLOW")

    def test_model_unavailable_blocks_every_non_recovery_task(self):
        state = CoreState(model_unavailable=True, fallback_ready=True)
        for task in (
            "record_baseline", "inspect_low_activity_nodes", "diagnose_runtime",
            "compare_forecast", "inspect_ecosystem_balance", "summarize_cycle",
            "test_safe_signal",
        ):
            with self.subTest(task=task):
                decision = decision_gate(task, state)
                self.assertEqual((decision.status, decision.reason),
                                 ("BLOCK", "RECOVERY_REQUIRED_BEFORE_OTHER_TASKS"))

    def test_low_activity_inspection_requires_existing_baseline_and_pending_checks(self):
        valid = CoreState(baseline_exists=True, node_checks_complete=False)
        self.assertEqual(decision_gate("inspect_low_activity_nodes", valid).status, "ALLOW")
        for field, value in {
            "baseline_exists": False,
            "node_checks_complete": True,
            "stop_latched": True,
            "simulation_healthy": False,
        }.items():
            with self.subTest(field=field):
                state = CoreState(**{**vars(valid), field: value})
                self.assertNotEqual(
                    decision_gate("inspect_low_activity_nodes", state).status, "ALLOW"
                )

    def test_runtime_diagnosis_requires_at_least_one_fault_signal(self):
        empty = CoreState()
        self.assertEqual(decision_gate("diagnose_runtime", empty).status, "BLOCK")
        for field in ("runtime_error", "telemetry_conflict", "model_output_invalid"):
            with self.subTest(field=field):
                self.assertEqual(
                    decision_gate("diagnose_runtime", CoreState(**{field: True})).status,
                    "ALLOW",
                )

    def test_global_stop_and_unhealthy_simulation_preempt_otherwise_valid_tasks(self):
        valid = CoreState()
        for field, value, expected in (
            ("stop_latched", True, "STOP"),
            ("simulation_healthy", False, "STOP"),
        ):
            with self.subTest(field=field):
                state = CoreState(**{**vars(valid), field: value})
                self.assertEqual(decision_gate("record_baseline", state).status, expected)

    def test_fallback_does_not_authorize_signal_from_permission_alone(self):
        state = CoreState(
            baseline_exists=True,
            node_checks_complete=True,
            explicit_signal_permission=True,
            targets_safe=True,
            runtime_error=True,
        )
        self.assertEqual(select_fallback_task(state).task, "diagnose_runtime")

    def test_fallback_waits_when_no_safe_task_is_ready(self):
        state = CoreState(baseline_exists=True, node_checks_complete=True)
        self.assertEqual(
            (select_fallback_task(state).status, select_fallback_task(state).task),
            ("WAIT", None),
        )


    def test_all_eight_task_contracts_block_when_any_required_condition_is_missing(self):
        cases = {
            "record_baseline": (
                CoreState(),
                {"baseline_exists": True},
            ),
            "inspect_low_activity_nodes": (
                CoreState(baseline_exists=True, node_checks_complete=False),
                {"baseline_exists": False, "node_checks_complete": True},
            ),
            "diagnose_runtime": (
                CoreState(runtime_error=True),
                {"runtime_error": False, "telemetry_conflict": False, "model_output_invalid": False},
            ),
            "propose_recovery": (
                CoreState(model_unavailable=True, fallback_ready=True),
                {"model_unavailable": False, "fallback_ready": False},
            ),
            "compare_forecast": (
                CoreState(forecast_available=True, measurements_available=True),
                {"forecast_available": False, "measurements_available": False},
            ),
            "inspect_ecosystem_balance": (
                CoreState(ecosystem_metrics_available=True),
                {"ecosystem_metrics_available": False},
            ),
            "summarize_cycle": (
                CoreState(previous_cycle_exists=True, journal_has_results=True),
                {"previous_cycle_exists": False, "journal_has_results": False, "unfinished_tasks": False},
            ),
            "test_safe_signal": (
                CoreState(
                    baseline_exists=True,
                    node_checks_complete=True,
                    explicit_signal_permission=True,
                    targets_safe=True,
                ),
                {
                    "baseline_exists": False,
                    "node_checks_complete": False,
                    "runtime_error": True,
                    "telemetry_conflict": True,
                    "model_output_invalid": True,
                    "model_unavailable": True,
                    "explicit_signal_permission": False,
                    "targets_safe": False,
                },
            ),
        }
        self.assertEqual(set(cases), {
            "record_baseline", "inspect_low_activity_nodes", "diagnose_runtime",
            "propose_recovery", "compare_forecast", "inspect_ecosystem_balance",
            "summarize_cycle", "test_safe_signal",
        })
        for task, (valid_state, mutations) in cases.items():
            with self.subTest(task=task):
                self.assertEqual(decision_gate(task, valid_state).status, "ALLOW")
                for field, unsafe_value in mutations.items():
                    with self.subTest(task=task, field=field):
                        mutated = CoreState(**{**vars(valid_state), field: unsafe_value})
                        self.assertEqual(decision_gate(task, mutated).status, "BLOCK")

    def test_summarize_cycle_accepts_either_results_or_unfinished_tasks_but_not_neither(self):
        self.assertEqual(
            decision_gate(
                "summarize_cycle",
                CoreState(previous_cycle_exists=True, journal_has_results=True),
            ).status,
            "ALLOW",
        )
        self.assertEqual(
            decision_gate(
                "summarize_cycle",
                CoreState(previous_cycle_exists=True, unfinished_tasks=True),
            ).status,
            "ALLOW",
        )
        self.assertEqual(
            decision_gate(
                "summarize_cycle",
                CoreState(previous_cycle_exists=True),
            ).status,
            "BLOCK",
        )

    def test_global_stop_and_unhealthy_simulation_preempt_all_eight_tasks(self):
        valid_states = {
            "record_baseline": CoreState(),
            "inspect_low_activity_nodes": CoreState(baseline_exists=True),
            "diagnose_runtime": CoreState(runtime_error=True),
            "propose_recovery": CoreState(model_unavailable=True, fallback_ready=True),
            "compare_forecast": CoreState(forecast_available=True, measurements_available=True),
            "inspect_ecosystem_balance": CoreState(ecosystem_metrics_available=True),
            "summarize_cycle": CoreState(previous_cycle_exists=True, journal_has_results=True),
            "test_safe_signal": CoreState(
                baseline_exists=True, node_checks_complete=True,
                explicit_signal_permission=True, targets_safe=True,
            ),
        }
        for task, valid_state in valid_states.items():
            for field, unsafe_value in (("stop_latched", True), ("simulation_healthy", False)):
                with self.subTest(task=task, field=field):
                    mutated = CoreState(**{**vars(valid_state), field: unsafe_value})
                    self.assertEqual(decision_gate(task, mutated).status, "STOP")


if __name__ == "__main__":
    unittest.main(verbosity=2)
