import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from repair_controller_v4 import IntegrityError, RepairControllerV4


KEY = b"neuro-core-test-key-32-bytes-minimum!!"


class RepairControllerV4Tests(unittest.TestCase):
    def make_controller(self, root):
        return RepairControllerV4(Path(root) / "repair.json", KEY, max_attempts=5)

    def test_normal_recovery_close_and_reload(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "repair.json"
            controller = RepairControllerV4(path, KEY, max_attempts=5)
            self.assertEqual(controller.start_attempt(), "ALLOW")
            self.assertEqual(controller.finish_attempt(True), "RECOVERED")
            evidence_id = next(iter(controller.evidence_registry))
            self.assertEqual(controller.validate_evidence(evidence_id), (True, "EVIDENCE_VALID"))
            self.assertEqual(
                controller.close_incident(True, evidence_id), "INCIDENT_CLOSED"
            )

            restored = RepairControllerV4(path, KEY, max_attempts=5)
            self.assertIn(evidence_id, restored.used_evidence)
            self.assertEqual(restored.attempts, 0)
            self.assertFalse(restored.recovered)
            self.assertTrue(any(
                e["event"] == f"INCIDENT_CLOSED:{evidence_id}"
                for e in restored.events
            ))
            self.assertTrue(any(
                e["event"] == "NEW_INCIDENT_CREATED"
                for e in restored.events
            ))

    def test_evidence_replay_is_blocked(self):
        with tempfile.TemporaryDirectory() as root:
            c = self.make_controller(root)
            c.start_attempt()
            c.finish_attempt(True)
            evidence_id = next(iter(c.evidence_registry))
            self.assertEqual(c.close_incident(True, evidence_id), "INCIDENT_CLOSED")
            self.assertEqual(c.close_incident(True, evidence_id), "BLOCK_UNRESOLVED")
            self.assertIn(evidence_id, c.used_evidence)
            self.assertEqual(c.validate_evidence(evidence_id), (False, "EVIDENCE_ALREADY_USED"))

    def test_missing_operator_confirmation_is_blocked(self):
        with tempfile.TemporaryDirectory() as root:
            c = self.make_controller(root)
            c.start_attempt()
            c.finish_attempt(True)
            evidence_id = next(iter(c.evidence_registry))
            self.assertEqual(
                c.close_incident(False, evidence_id), "BLOCK_OPERATOR_CONFIRMATION"
            )

    def test_five_failures_lock_controller(self):
        with tempfile.TemporaryDirectory() as root:
            c = self.make_controller(root)
            for _ in range(5):
                self.assertEqual(c.start_attempt(), "ALLOW")
                result = c.finish_attempt(False)
            self.assertEqual(result, "STOP")
            self.assertEqual(c.start_attempt(), "STOP")
            self.assertEqual(c.attempts, 5)

    def test_wrong_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "repair.json"
            RepairControllerV4(path, KEY, max_attempts=5)
            with self.assertRaises(IntegrityError):
                RepairControllerV4(path, b"wrong-key-material-32-bytes-long!!", 5)

    def test_journal_edit_is_rejected_even_if_outer_mac_is_recomputed(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "repair.json"
            c = RepairControllerV4(path, KEY, max_attempts=5)
            c.start_attempt()
            c.finish_attempt(True)
            envelope = json.loads(path.read_text(encoding="utf-8"))
            payload = envelope["payload"]
            payload["events"] = [
                e for e in payload["events"] if e["event"] != "REPAIR_RECOVERED"
            ]
            # Re-signing the outer envelope must not repair the event-chain MACs.
            envelope["hmac_sha256"] = c._mac(payload)
            path.write_text(json.dumps(envelope), encoding="utf-8")
            with self.assertRaises(IntegrityError):
                RepairControllerV4(path, KEY, max_attempts=5)

    def test_interrupted_attempt_locks_after_restart(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "repair.json"
            c = RepairControllerV4(path, KEY, max_attempts=5)
            self.assertEqual(c.start_attempt(), "ALLOW")
            restored = RepairControllerV4(path, KEY, max_attempts=5)
            self.assertTrue(restored.interrupted)
            self.assertTrue(restored.locked)
            self.assertFalse(restored.active)
            self.assertEqual(restored.start_attempt(), "STOP")


    def test_truthy_non_boolean_operator_confirmation_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            c = self.make_controller(root)
            c.start_attempt()
            c.finish_attempt(True)
            evidence_id = next(iter(c.evidence_registry))
            self.assertEqual(
                c.close_incident("yes", evidence_id),
                "BLOCK_OPERATOR_CONFIRMATION",
            )

    def test_non_boolean_repair_result_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            c = self.make_controller(root)
            c.start_attempt()
            with self.assertRaises(TypeError):
                c.finish_attempt("false")
            self.assertTrue(c.active)

    def test_boolean_attempt_counter_in_authenticated_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "repair.json"
            c = RepairControllerV4(path, KEY, max_attempts=5)
            envelope = json.loads(path.read_text(encoding="utf-8"))
            envelope["payload"]["attempts"] = True
            envelope["hmac_sha256"] = c._mac(envelope["payload"])
            path.write_text(json.dumps(envelope), encoding="utf-8")
            with self.assertRaises(IntegrityError):
                RepairControllerV4(path, KEY, max_attempts=5)


    def test_recovered_state_without_registered_evidence_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "repair.json"
            c = RepairControllerV4(path, KEY, max_attempts=5)
            c.start_attempt()
            c.finish_attempt(True)
            envelope = json.loads(path.read_text(encoding="utf-8"))
            envelope["payload"]["evidence_registry"] = {}
            envelope["hmac_sha256"] = c._mac(envelope["payload"])
            path.write_text(json.dumps(envelope), encoding="utf-8")
            with self.assertRaises(IntegrityError):
                RepairControllerV4(path, KEY, max_attempts=5)

    def test_used_evidence_must_exist_in_registry(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "repair.json"
            c = RepairControllerV4(path, KEY, max_attempts=5)
            envelope = json.loads(path.read_text(encoding="utf-8"))
            envelope["payload"]["used_evidence"] = ["not-registered"]
            envelope["hmac_sha256"] = c._mac(envelope["payload"])
            path.write_text(json.dumps(envelope), encoding="utf-8")
            with self.assertRaises(IntegrityError):
                RepairControllerV4(path, KEY, max_attempts=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
