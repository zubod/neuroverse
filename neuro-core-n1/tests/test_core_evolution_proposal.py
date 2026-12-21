import json
import tempfile
import unittest
from pathlib import Path

from core_evolution.proposal import (
    ProposalValidationError,
    load_proposal,
    load_schema,
    validate_proposal,
)


def valid_proposal():
    return {
        "schema_version": "evolution.proposal.v1",
        "proposal_id": "cap.inspect.metrics.v1",
        "capability_name": "inspect_metrics",
        "purpose": "Inspect bounded local telemetry metrics and report anomalies.",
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


class EvolutionProposalValidationTests(unittest.TestCase):
    def test_valid_proposal_passes(self):
        validate_proposal(valid_proposal())

    def test_execution_mode_cannot_request_execution(self):
        proposal = valid_proposal()
        proposal["execution_mode"] = "execute"
        with self.assertRaisesRegex(ProposalValidationError, "execution_mode"):
            validate_proposal(proposal)

    def test_network_access_must_be_boolean_false_not_numeric_zero(self):
        proposal = valid_proposal()
        proposal["sandbox_plan"]["network_access"] = 0
        with self.assertRaisesRegex(ProposalValidationError, "network_access"):
            validate_proposal(proposal)

    def test_runtime_limit_must_be_integer_not_boolean(self):
        proposal = valid_proposal()
        proposal["sandbox_plan"]["max_runtime_seconds"] = True
        with self.assertRaisesRegex(ProposalValidationError, "max_runtime_seconds"):
            validate_proposal(proposal)

    def test_unexpected_properties_are_rejected(self):
        proposal = valid_proposal()
        proposal["shell_command"] = "not allowed"
        with self.assertRaisesRegex(ProposalValidationError, "unexpected property"):
            validate_proposal(proposal)

    def test_missing_evidence_is_rejected(self):
        proposal = valid_proposal()
        proposal["gap_evidence"] = []
        with self.assertRaisesRegex(ProposalValidationError, "minItems"):
            validate_proposal(proposal)

    def test_invalid_identifier_is_rejected(self):
        proposal = valid_proposal()
        proposal["proposal_id"] = "Bad ID"
        with self.assertRaisesRegex(ProposalValidationError, "pattern"):
            validate_proposal(proposal)

    def test_high_resource_limits_are_rejected(self):
        proposal = valid_proposal()
        proposal["sandbox_plan"]["max_runtime_seconds"] = 601
        with self.assertRaisesRegex(ProposalValidationError, "maximum"):
            validate_proposal(proposal)

    def test_duplicate_json_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposal.json"
            path.write_text('{"schema_version":"evolution.proposal.v1","schema_version":"bad"}', encoding="utf-8")
            with self.assertRaisesRegex(ProposalValidationError, "duplicate JSON key"):
                load_proposal(path)

    def test_malformed_metric_name_type_returns_validation_error(self):
        proposal = valid_proposal()
        proposal["success_metrics"][0]["metric"] = ["not", "a", "string"]
        with self.assertRaises(ProposalValidationError):
            validate_proposal(proposal)

    def test_must_be_zero_metric_requires_zero_target(self):
        proposal = valid_proposal()
        proposal["success_metrics"][0]["comparison"] = "must_be_zero"
        proposal["success_metrics"][0]["target"] = 1
        with self.assertRaisesRegex(ProposalValidationError, "target must be 0"):
            validate_proposal(proposal)

    def test_schema_with_unsupported_keyword_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "schema.json"
            schema = load_schema()
            schema["properties"]["purpose"]["format"] = "custom-format"
            path.write_text(json.dumps(schema), encoding="utf-8")
            with self.assertRaisesRegex(ProposalValidationError, "unsupported JSON Schema keywords"):
                validate_proposal(valid_proposal(), path)

    def test_nonstandard_json_constants_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposal.json"
            proposal = valid_proposal()
            proposal["success_metrics"][0]["target"] = float("nan")
            path.write_text(json.dumps(proposal), encoding="utf-8")
            with self.assertRaisesRegex(ProposalValidationError, "non-standard JSON constant"):
                load_proposal(path)


if __name__ == "__main__":
    unittest.main()
