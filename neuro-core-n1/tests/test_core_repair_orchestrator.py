import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from core_repair_orchestrator import execute_authorized_recovery
from core_supervisor_v4 import CoreState
from repair_controller_v4 import RepairControllerV4


KEY = b"neuro-core-orchestrator-test-key-32!!"


class CoreRepairOrchestratorTests(unittest.TestCase):
    def make_controller(self, root):
        return RepairControllerV4(Path(root) / "repair.json", KEY, max_attempts=5)

    def test_authorized_executor_runs_and_registers_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            controller = self.make_controller(root)
            called = []
            result = execute_authorized_recovery(
                CoreState(model_unavailable=True, fallback_ready=True),
                controller,
                lambda: called.append("ran") is None or True,
            )
            self.assertEqual(result.authorization, "ALLOW")
            self.assertEqual(result.controller_status, "RECOVERED")
            self.assertEqual(called, ["ran"])
            self.assertIsNotNone(result.evidence_id)
            self.assertEqual(
                controller.validate_evidence(result.evidence_id),
                (True, "EVIDENCE_VALID"),
            )

    def test_executor_is_not_called_without_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            controller = self.make_controller(root)
            called = []
            result = execute_authorized_recovery(
                CoreState(model_unavailable=True, fallback_ready=False),
                controller,
                lambda: called.append("ran") is None,
            )
            self.assertEqual(result.authorization, "STOP")
            self.assertEqual(result.controller_status, "NOT_STARTED")
            self.assertEqual(called, [])
            self.assertEqual(controller.attempts, 0)

    def test_failed_executor_consumes_attempt_and_allows_retry(self):
        with tempfile.TemporaryDirectory() as root:
            controller = self.make_controller(root)
            result = execute_authorized_recovery(
                CoreState(model_unavailable=True, fallback_ready=True),
                controller,
                lambda: False,
            )
            self.assertEqual(result.controller_status, "RETRY_ALLOWED")
            self.assertEqual(controller.attempts, 1)
            self.assertFalse(controller.recovered)

    def test_non_boolean_executor_result_is_failure_not_success(self):
        with tempfile.TemporaryDirectory() as root:
            controller = self.make_controller(root)
            result = execute_authorized_recovery(
                CoreState(model_unavailable=True, fallback_ready=True),
                controller,
                lambda: "recovered",
            )
            self.assertEqual(result.detail, "EXECUTOR_RESULT_MUST_BE_BOOL")
            self.assertEqual(result.controller_status, "RETRY_ALLOWED")
            self.assertFalse(controller.recovered)

    def test_executor_exception_is_recorded_as_failed_attempt(self):
        with tempfile.TemporaryDirectory() as root:
            controller = self.make_controller(root)
            def broken():
                raise RuntimeError("simulated failure")
            result = execute_authorized_recovery(
                CoreState(model_unavailable=True, fallback_ready=True),
                controller,
                broken,
            )
            self.assertEqual(result.detail, "EXECUTOR_ERROR:RuntimeError")
            self.assertEqual(result.controller_status, "RETRY_ALLOWED")
            self.assertEqual(controller.attempts, 1)
            self.assertFalse(controller.active)


    def test_persistence_failure_is_not_reported_as_recovery(self):
        with tempfile.TemporaryDirectory() as root:
            controller = self.make_controller(root)
            original_write = controller._write_payload
            writes = []
            def fail_after_start(payload):
                if not writes:
                    writes.append("start")
                    return original_write(payload)
                raise OSError("simulated disk failure")
            controller._write_payload = fail_after_start
            result = execute_authorized_recovery(
                CoreState(model_unavailable=True, fallback_ready=True),
                controller,
                lambda: True,
            )
            self.assertEqual(result.controller_status, "PERSISTENCE_ERROR")
            self.assertFalse(controller.recovered)
            self.assertTrue(controller.active)
            controller._write_payload = original_write


if __name__ == "__main__":
    unittest.main(verbosity=2)
