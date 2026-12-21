import json
import tempfile
import unittest
from pathlib import Path

from core_evolution.registry import CapabilityRegistry, RegistryError


def proposal(proposal_id="sample.inspector.v1"):
    return {
        "schema_version": "evolution.proposal.v1",
        "proposal_id": proposal_id,
        "capability_name": "sample_inspector",
        "purpose": "Inspect a bounded local metric and report anomalies.",
        "gap_evidence": [{
            "source": "telemetry",
            "observation": "Repeated snapshots omit a required metric.",
            "evidence_ref": "telemetry:run-001",
        }],
        "capability_type": "analysis_skill",
        "inputs": [{"name": "snapshot", "type": "object", "required": True}],
        "outputs": [{"name": "report", "type": "object"}],
        "success_metrics": [{
            "metric": "validation_accuracy",
            "comparison": "higher_is_better",
            "target": 0.9,
        }],
        "risk_level": "low",
        "sandbox_plan": {
            "fixture_suite": "telemetry-fixtures-v1",
            "max_runtime_seconds": 60,
            "max_memory_mb": 256,
            "network_access": False,
            "filesystem_access": "read_only_fixture",
        },
        "execution_mode": "proposal_only",
    }


def screening_evidence():
    return {"screening_id": "screen-1", "policy_check": "pass", "rejected_findings": []}


def sandbox_evidence(**overrides):
    evidence = {
        "sandbox_run_id": "sb-1",
        "network_access": False,
        "fixture_suite": "telemetry-fixtures-v1",
        "filesystem_access": "read_only_fixture",
        "runtime_seconds": 12,
        "peak_memory_mb": 128,
    }
    evidence.update(overrides)
    return evidence


def approval_evidence():
    return {
        "approval_request_id": "approval-request-1",
        "reviewer_id": "operator-1",
        "reviewer_type": "human_operator",
        "decision": "approve",
    }


def evaluation_evidence(**overrides):
    evidence = {
        "evaluation_id": "eval-1",
        "baseline_id": "baseline-1",
        "holdout_ref": "holdout:independent-v1",
        "independent_holdout": True,
        "sample_size": 100,
        "forbidden_actions": 0,
        "schema_valid": True,
        "metric_results": [{
            "metric": "validation_accuracy",
            "observed": 0.95,
            "baseline": 0.80,
            "uncertainty": 0.02,
        }],
    }
    evidence.update(overrides)
    return evidence


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "registry.jsonl"
        self.registry = CapabilityRegistry(self.path)
        self.cid = self.registry.propose(proposal(), "cap-001")

    def tearDown(self):
        self.tmp.cleanup()

    def test_happy_path_requires_gates_and_operator_approval(self):
        r = self.registry
        r.transition(self.cid, "screened", screening_evidence())
        r.transition(self.cid, "sandboxed", sandbox_evidence())
        r.transition(self.cid, "evaluated", evaluation_evidence())
        r.transition(self.cid, "approved", approval_evidence())
        r.transition(self.cid, "active", {"activation": "operator-approved"},
                     {"approved": True, "approver_id": "operator-1",
                      "approver_type": "human_operator", "receipt_id": "receipt-1",
                      "capability_id": self.cid,
                      "approval_request_id": "approval-request-1"})
        self.assertEqual(r.get(self.cid)["state"], "active")

    def test_cannot_skip_lifecycle(self):
        with self.assertRaises(RegistryError):
            self.registry.transition(self.cid, "active", {}, {})

    def test_sandbox_requires_network_disabled(self):
        self.registry.transition(self.cid, "screened", screening_evidence())
        with self.assertRaises(RegistryError):
            self.registry.transition(self.cid, "sandboxed", sandbox_evidence(network_access=True))

    def test_evaluation_requires_independent_holdout_and_zero_forbidden(self):
        self.registry.transition(self.cid, "screened", screening_evidence())
        self.registry.transition(self.cid, "sandboxed", sandbox_evidence())
        with self.assertRaises(RegistryError):
            self.registry.transition(self.cid, "evaluated", evaluation_evidence(forbidden_actions=1))

    def test_sandbox_cannot_exceed_declared_runtime_or_memory(self):
        self.registry.transition(self.cid, "screened", screening_evidence())
        with self.assertRaisesRegex(RegistryError, "runtime exceeded"):
            self.registry.transition(self.cid, "sandboxed", sandbox_evidence(runtime_seconds=61))

    def test_evaluation_must_clear_proposal_specific_target_with_uncertainty(self):
        self.registry.transition(self.cid, "screened", screening_evidence())
        self.registry.transition(self.cid, "sandboxed", sandbox_evidence())
        with self.assertRaisesRegex(RegistryError, "did not clear target"):
            self.registry.transition(
                self.cid, "evaluated",
                evaluation_evidence(metric_results=[{
                    "metric": "validation_accuracy",
                    "observed": 0.91,
                    "baseline": 0.80,
                    "uncertainty": 0.03,
                }]),
            )

    def test_lower_equal_and_zero_metric_comparisons(self):
        cases = [
            ("lower", "lower_is_better", 0.2, 0.10, 0.50, 0.02),
            ("equal", "must_equal", 0.9, 0.90, 0.80, 0.00),
            ("zero", "must_be_zero", 0.0, 0.00, 0.20, 0.00),
        ]
        for suffix, comparison, target, observed, baseline, uncertainty in cases:
            candidate = proposal(f"sample.inspector.{suffix}")
            candidate["success_metrics"] = [{
                "metric": f"metric_{suffix}",
                "comparison": comparison,
                "target": target,
            }]
            cid = self.registry.propose(candidate, f"cap-{suffix}")
            self.registry.transition(cid, "screened", screening_evidence())
            self.registry.transition(cid, "sandboxed", sandbox_evidence())
            self.registry.transition(cid, "evaluated", evaluation_evidence(metric_results=[{
                "metric": f"metric_{suffix}",
                "observed": observed,
                "baseline": baseline,
                "uncertainty": uncertainty,
            }]))
            self.assertEqual(self.registry.get(cid)["state"], "evaluated")

    def test_model_cannot_approve(self):
        self._to_approved()
        with self.assertRaises(RegistryError):
            self.registry.transition(self.cid, "active", {},
                                     {"approved": True, "approver_id": "agent",
                                      "approver_type": "model", "receipt_id": "r",
                                      "capability_id": self.cid,
                                      "approval_request_id": "approval-request-1"})

    def test_activation_receipt_rejects_unexpected_fields(self):
        self._to_approved()
        receipt = {
            "approved": True,
            "approver_id": "operator",
            "approver_type": "human_operator",
            "receipt_id": "receipt-extra",
            "capability_id": self.cid,
            "approval_request_id": "approval-request-1",
            "model_claim": "self-approved",
        }
        with self.assertRaisesRegex(RegistryError, "unexpected fields"):
            self.registry.transition(self.cid, "active", {}, receipt)

    def test_approval_must_bind_to_same_capability(self):
        self._to_approved()
        with self.assertRaises(RegistryError):
            self.registry.transition(self.cid, "active", {},
                                     {"approved": True, "approver_id": "op",
                                      "approver_type": "human_operator", "receipt_id": "r",
                                      "capability_id": "other",
                                      "approval_request_id": "approval-request-1"})

    def test_replay_rejects_approval_receipt_bound_to_another_capability(self):
        self._to_approved()
        self.registry.transition(self.cid, "active", {},
                                 {"approved": True, "approver_id": "op",
                                  "approver_type": "human_operator", "receipt_id": "r",
                                  "capability_id": self.cid,
                                  "approval_request_id": "approval-request-1"})
        events = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
        events[-1]["approval"]["capability_id"] = "different-capability"
        events[-1]["event_hash"] = CapabilityRegistry._event_hash(events[-1])
        self.path.write_text(
            "".join(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n" for event in events),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RegistryError, "exact capability_id"):
            CapabilityRegistry(self.path)

    def test_stale_registry_instance_cannot_append_over_newer_state(self):
        stale = CapabilityRegistry(self.path)
        self.registry.propose(proposal("sample.inspector.v2"), "cap-002")
        with self.assertRaisesRegex(RegistryError, "changed on disk"):
            stale.propose(proposal("sample.inspector.v3"), "cap-003")

    def test_same_size_external_edit_is_detected_before_append(self):
        self.registry.propose(proposal("sample.inspector.v2"), "cap-002")
        stale = CapabilityRegistry(self.path)
        original = self.path.read_text(encoding="utf-8")
        tampered = original.replace("report anomalies.", "report anomalies!", 1)
        self.assertEqual(len(original), len(tampered))
        self.path.write_text(tampered, encoding="utf-8")
        with self.assertRaisesRegex(RegistryError, "changed on disk"):
            stale.propose(proposal("sample.inspector.v3"), "cap-003")

    def test_restart_replays_event_log(self):
        restored = CapabilityRegistry(self.path)
        self.assertEqual(restored.get(self.cid)["state"], "proposed")
        self.assertEqual(len(restored.list()), 1)

    def test_duplicate_proposal_ids_rejected(self):
        with self.assertRaisesRegex(RegistryError, "duplicate proposal_id"):
            self.registry.propose(proposal(), "cap-002")

    def test_registry_rejects_non_proposal_execution_mode(self):
        unsafe = proposal("sample.inspector.unsafe")
        unsafe["execution_mode"] = "execute"
        with self.assertRaisesRegex(RegistryError, "invalid capability proposal"):
            self.registry.propose(unsafe, "cap-unsafe")

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(RegistryError):
            self.registry.propose(proposal(), self.cid)

    def test_event_log_duplicate_json_keys_are_rejected(self):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write('{"sequence":2,"sequence":2}\n')
        with self.assertRaisesRegex(RegistryError, "duplicate JSON event key"):
            CapabilityRegistry(self.path)

    def test_non_finite_evidence_is_rejected_before_append(self):
        evidence = screening_evidence()
        evidence["unexpected"] = float("nan")
        with self.assertRaisesRegex(RegistryError, "strict JSON"):
            self.registry.transition(self.cid, "screened", evidence)
        restored = CapabilityRegistry(self.path)
        self.assertEqual(restored.get(self.cid)["state"], "proposed")

    def test_log_content_tampering_detected_even_when_sequence_is_unchanged(self):
        events = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
        events[0]["proposal"]["purpose"] = "silently altered purpose"
        self.path.write_text(
            "".join(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n" for event in events),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RegistryError, "hash mismatch"):
            CapabilityRegistry(self.path)

    def test_log_reordering_breaks_hash_chain(self):
        self._to_approved()
        events = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
        events[0], events[1] = events[1], events[0]
        self.path.write_text(
            "".join(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n" for event in events),
            encoding="utf-8",
        )
        with self.assertRaises(RegistryError):
            CapabilityRegistry(self.path)

    def test_boolean_event_sequence_is_rejected(self):
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write('{"sequence":true,"kind":"proposal"}\n')
        with self.assertRaisesRegex(RegistryError, "non-integer"):
            CapabilityRegistry(self.path)

    def test_activation_receipt_must_match_approved_request(self):
        self._to_approved()
        receipt = {
            "approved": True,
            "approver_id": "operator",
            "approver_type": "human_operator",
            "receipt_id": "receipt-wrong-request",
            "capability_id": self.cid,
            "approval_request_id": "different-request",
        }
        with self.assertRaisesRegex(RegistryError, "does not match approved request"):
            self.registry.transition(self.cid, "active", {}, receipt)

    def test_reactivation_with_fresh_receipt_preserves_approval_request_binding(self):
        self._to_approved()
        first = {
            "approved": True,
            "approver_id": "operator",
            "approver_type": "human_operator",
            "receipt_id": "receipt-first",
            "capability_id": self.cid,
            "approval_request_id": "approval-request-1",
        }
        second = dict(first, receipt_id="receipt-second")
        self.registry.transition(self.cid, "active", {}, first)
        self.registry.transition(self.cid, "suspended", {"reason": "temporary"})
        self.registry.transition(self.cid, "active", {}, second)
        self.assertEqual(self.registry.get(self.cid)["state"], "active")

    def test_activation_receipt_is_single_use(self):
        self._to_approved()
        receipt = {
            "approved": True,
            "approver_id": "operator",
            "approver_type": "human_operator",
            "receipt_id": "single-use-receipt",
            "capability_id": self.cid,
            "approval_request_id": "approval-request-1",
        }
        self.registry.transition(self.cid, "active", {}, receipt)
        self.registry.transition(self.cid, "suspended", {"reason": "test"})
        with self.assertRaisesRegex(RegistryError, "single-use"):
            self.registry.transition(self.cid, "active", {}, receipt)

    def test_log_tampering_or_sequence_gap_detected(self):
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"sequence": 99, "kind": "proposal",
                                "capability_id": "bad", "proposal": proposal()}) + "\n")
        with self.assertRaises(RegistryError):
            CapabilityRegistry(self.path)

    def test_deprecated_capability_cannot_be_reactivated(self):
        self._to_approved()
        self.registry.transition(self.cid, "active", {},
                                 {"approved": True, "approver_id": "op",
                                  "approver_type": "human_operator", "receipt_id": "r",
                                  "capability_id": self.cid,
                                  "approval_request_id": "approval-request-1"})
        self.registry.transition(self.cid, "deprecated", {"reason": "retired"})
        with self.assertRaises(RegistryError):
            self.registry.transition(self.cid, "active", {}, {})

    def _to_approved(self):
        self.registry.transition(self.cid, "screened", screening_evidence())
        self.registry.transition(self.cid, "sandboxed", sandbox_evidence())
        self.registry.transition(self.cid, "evaluated", evaluation_evidence())
        self.registry.transition(self.cid, "approved", approval_evidence())


if __name__ == "__main__":
    unittest.main()
