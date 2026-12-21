import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from extract_n1_candidates_from_report import extract_candidates, validate_trace


def valid_context():
    return {
        "goalClass": "low_activity",
        "network": {
            "nodeCount": 64, "edgeCount": 120, "meanActivity": 0.07, "variance": 0.0,
            "activeNodes": 0, "minActivity": 0.07, "maxActivity": 0.07,
            "nodeActivity": [0.07] * 64,
        },
        "runtime": {
            "inferenceBackend": "webllm", "enginePresent": True, "cpuModelLoaded": False,
            "cpuModelLoading": False, "recoveryRequired": False, "gpuApiPresent": True,
            "gpuAdapterBlocked": False, "busy": False, "paused": False, "autonomous": True,
        },
        "selfModel": {
            "observedCycles": 3, "successRate": 0.67, "consecutiveFailures": 0,
            "lastOutcome": "partial", "weakestCapability": "codeValidation",
            "weakestCapabilityScore": 0.29,
            "capabilities": {"planning": 0.54, "codeValidation": 0.29, "feedbackUse": 0.51},
        },
        "taskQueue": {"planned": 2, "running": 0, "partial": 1, "completed": 4, "abandoned": 0},
        "ecosystem": {
            "tick": 100, "alive": 15, "plants": 300, "seeds": 12,
            "plantDistribution": [19] * 12 + [18] * 4, "seedDistribution": [1] * 12 + [0] * 4,
            "creatureDistribution": [1] * 15 + [0],
        },
        "recentSignals": [
            {"cycle": 2, "intensity": 0.51, "meanBefore": 0.02, "meanActivity": 0.04,
             "activityDelta": 0.02, "targetCount": 3, "modelAccepted": True}
        ],
    }


def valid_trace(operation_id="nvop-test", cycle=1):
    return {
        "traceVersion": 1, "operationId": operation_id, "sourceGroupId": "nv-session-test", "cycle": cycle,
        "startedAt": "2026-12-19T10:00:00Z", "finishedAt": "2026-12-19T10:01:00Z",
        "source_type": "observed_telemetry", "synthetic": False,
        "review_status": "pending_review", "training_eligible": False, "candidate_task": None,
        "decisionContext": valid_context(),
        "selection": {
            "source": "telemetry_goal", "selectedTaskKind": None, "selectedTaskPriority": None,
            "selectedTaskStatus": None, "selectedTaskAttempts": 0, "selectedTaskFailedAttempts": 0,
        },
        "plan": {"taskCount": 2, "taskKinds": ["analysis", "experiment"],
                 "planningAccepted": True, "noveltyVerified": True},
        "result": {
            "outcome": "partial", "cycleCompleted": True, "modelUnavailable": False,
            "planningModelAccepted": True, "signalModelAccepted": True,
            "codeGenerationCompleted": False, "codeFallbackUsed": True,
            "feedbackMeasured": True, "feedbackUseful": False, "feedbackApplied": False,
            "taskExecutionVerified": False, "taskExecutionStatus": "partial", "failureClass": "none",
        },
        "signal": {"intensity": 0.51, "meanBefore": 0.02, "meanActivity": 0.04,
                   "activityDelta": 0.02, "targetCount": 3, "modelAccepted": True},
        "postOutcomeContext": valid_context(),
    }


def write_report(path, report):
    path.write_text(
        "NEURO CORE DIAGNOSTIC REPORT\\n" + json.dumps(report, ensure_ascii=False),
        encoding="utf-8",
    )


class ExtractN1CandidatesTests(unittest.TestCase):
    def make_report(self, traces=None, version=10):
        return {
            "reportVersion": version,
            "generatedAt": "2026-12-19T10:02:00Z",
            "app": {"url": "https://private.example/path"},
            "device": {"userAgent": "PRIVATE-DEVICE-IDENTIFIER"},
            "memory": {
                "n1DecisionTrace": [valid_trace()] if traces is None else traces,
                "recentLog": [{"title": "PRIVATE TASK TITLE", "detail": "PRIVATE LOG DETAIL"}],
            },
        }

    def test_extracts_pending_review_candidate_without_private_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.txt"
            write_report(path, self.make_report())
            rows, summary = extract_candidates(path)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertIsNone(row["candidate_task"])
        self.assertEqual(row["review_status"], "pending_review")
        self.assertFalse(row["synthetic"])
        self.assertFalse(row["training_eligible"])
        self.assertEqual(summary["candidate_count"], 1)
        self.assertEqual(summary["source_group_count"], 1)
        self.assertNotEqual(row["source_group_id"], "nv-session-test")
        encoded = json.dumps(row, ensure_ascii=False)
        for forbidden in ("private.example", "PRIVATE-DEVICE-IDENTIFIER", "PRIVATE TASK TITLE", "PRIVATE LOG DETAIL"):
            self.assertNotIn(forbidden, encoded)

    def test_unknown_nested_private_fields_are_not_exported(self):
        trace = valid_trace("safe-projection")
        trace["decisionContext"]["privatePrompt"] = "PRIVATE PROMPT"
        trace["decisionContext"]["network"]["deviceId"] = "PRIVATE DEVICE"
        trace["decisionContext"]["runtime"]["userAgent"] = "PRIVATE USER AGENT"
        trace["decisionContext"]["selfModel"]["ownerSecret"] = "PRIVATE SECRET"
        trace["decisionContext"]["selfModel"]["capabilities"]["privateCapability"] = 0.99
        trace["selection"]["rawGoal"] = "PRIVATE GOAL"
        trace["plan"]["debugLog"] = "PRIVATE PLAN LOG"
        trace["result"]["rawException"] = "PRIVATE EXCEPTION"
        trace["signal"]["privateToken"] = "PRIVATE TOKEN"
        trace["postOutcomeContext"]["ecosystem"]["privateNote"] = "PRIVATE NOTE"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.txt"
            write_report(path, self.make_report([trace]))
            rows, _ = extract_candidates(path)
        encoded = json.dumps(rows[0], ensure_ascii=False)
        for forbidden in (
            "PRIVATE PROMPT", "PRIVATE DEVICE", "PRIVATE USER AGENT",
            "PRIVATE SECRET", "privateCapability", "PRIVATE GOAL", "PRIVATE PLAN LOG",
            "PRIVATE EXCEPTION", "PRIVATE TOKEN", "PRIVATE NOTE"
        ):
            self.assertNotIn(forbidden, encoded)
        self.assertNotIn("deviceId", rows[0]["input_context"]["network"])
        self.assertNotIn("userAgent", rows[0]["input_context"]["runtime"])
        self.assertNotIn("rawGoal", rows[0]["selection_context"])
        self.assertNotIn("debugLog", rows[0]["observed_plan"])
        self.assertNotIn("rawException", rows[0]["observed_result"])

    def test_candidate_identity_is_bound_to_exact_report_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.txt"
            second = Path(tmp) / "second.txt"
            original = self.make_report()
            changed = self.make_report()
            changed["generatedAt"] = "2026-12-20T10:02:00Z"
            write_report(first, original)
            write_report(second, changed)
            rows_a, summary_a = extract_candidates(first)
            rows_b, summary_b = extract_candidates(second)
        self.assertNotEqual(summary_a["source_report_sha256"], summary_b["source_report_sha256"])
        self.assertEqual(rows_a[0]["candidate_id"], rows_b[0]["candidate_id"])
        self.assertEqual(rows_a[0]["source_group_id"], rows_b[0]["source_group_id"])
        self.assertEqual(rows_a[0]["source_reference"].split("sha256:")[-1], summary_a["source_report_sha256"])

    def test_requires_report_version_10(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.txt"
            write_report(path, self.make_report(version=9))
            with self.assertRaisesRegex(ValueError, "reportVersion 10"):
                extract_candidates(path)

    def test_rejects_incomplete_trace(self):
        trace = valid_trace()
        trace["finishedAt"] = None
        with self.assertRaisesRegex(ValueError, "finishedAt"):
            validate_trace(trace)

    def test_rejects_invalid_node_activity_length(self):
        trace = valid_trace()
        trace["decisionContext"]["network"]["nodeActivity"] = [0.1] * 63
        with self.assertRaisesRegex(ValueError, "length must equal nodeCount"):
            validate_trace(trace)

    def test_rejects_reviewed_or_synthetic_trace(self):
        trace = valid_trace()
        trace["synthetic"] = True
        with self.assertRaisesRegex(ValueError, "provenance is invalid"):
            validate_trace(trace)

    def test_rejects_assigned_candidate_label_before_human_review(self):
        trace = valid_trace()
        trace["candidate_task"] = "diagnose_runtime"
        with self.assertRaisesRegex(ValueError, "must remain unassigned"):
            validate_trace(trace)

    def test_duplicate_operation_ids_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.txt"
            write_report(path, self.make_report([valid_trace("same"), valid_trace("same", 2)]))
            with self.assertRaisesRegex(ValueError, "duplicate operationId"):
                extract_candidates(path)

    def test_operation_id_is_not_exposed_in_candidate(self):
        private_id = "PRIVATE-USER-IDENTIFIER"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.txt"
            write_report(path, self.make_report([valid_trace(private_id)]))
            rows, _ = extract_candidates(path)
        encoded = json.dumps(rows[0], ensure_ascii=False)
        self.assertNotIn(private_id, encoded)
        self.assertEqual(len(rows[0]["source_trace_id"]), 64)


    def test_candidate_identity_and_session_group_are_stable_across_report_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            first_path = Path(tmp) / "first.txt"
            second_path = Path(tmp) / "second.txt"
            first = self.make_report()
            second = self.make_report()
            second["generatedAt"] = "2026-12-20T10:02:00Z"
            second["device"]["userAgent"] = "DIFFERENT-DEVICE-STRING"
            write_report(first_path, first)
            write_report(second_path, second)
            first_rows, _ = extract_candidates(first_path)
            second_rows, _ = extract_candidates(second_path)
        self.assertEqual(first_rows[0]["candidate_id"], second_rows[0]["candidate_id"])
        self.assertEqual(first_rows[0]["source_group_id"], second_rows[0]["source_group_id"])
        self.assertNotEqual(first_rows[0]["source_report_id"], second_rows[0]["source_report_id"])

    def test_no_trace_records_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.txt"
            write_report(path, self.make_report([]))
            with self.assertRaisesRegex(ValueError, "no N1 decision traces"):
                extract_candidates(path)

    def test_incomplete_trace_is_skipped_when_completed_trace_exists(self):
        incomplete = valid_trace("unfinished")
        incomplete["finishedAt"] = None
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.txt"
            write_report(path, self.make_report([incomplete, valid_trace("complete", 2)]))
            rows, summary = extract_candidates(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0]["source_trace_id"]), 64)
        self.assertNotEqual(rows[0]["source_trace_id"], "complete")
        self.assertEqual(summary["incomplete_trace_count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
