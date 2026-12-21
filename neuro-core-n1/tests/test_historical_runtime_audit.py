import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_historical_runtime_reports import audit_reports, parse_report


def report(version=1, generated_at="2026-12-19T10:00:00Z"):
    return {
        "reportVersion": version,
        "generatedAt": generated_at,
        "app": {"url": "https://private.example/path"},
        "device": {"userAgent": "PRIVATE-DEVICE-IDENTIFIER"},
        "runtime": {"enginePresent": True, "modelRecoveryRequired": False},
        "selfModel": {"successRate": 1.0, "lastOutcome": "success"},
        "memory": {
            "cycles": 2,
            "artifactCount": 1,
            "tasks": [{"title": "PRIVATE TASK TITLE"}],
            "signalHistory": [
                {"intensity": 0.99, "activityDelta": 0.03, "targets": [12, 34, 56], "modelAccepted": True},
                {"intensity": 0.5, "activityDelta": 0.01, "targets": [12, 34, 56], "modelAccepted": True},
            ],
            "recentLog": [
                {"title": "Повтор или общая задача пропущена", "detail": "PRIVATE LOG DETAIL"}
            ],
            "n1DecisionTrace": [
                {"traceVersion": 1, "operationId": "nvop-test", "finishedAt": "2026-12-19T10:01:00Z",
                 "review_status": "pending_review", "synthetic": False}
            ],
        },
        "network": {"meanActivity": 0.02, "activeNodes": 3},
    }


class HistoricalRuntimeAuditTests(unittest.TestCase):
    def write_report(self, obj, prefix="NEURO CORE DIAGNOSTIC REPORT\\n"):
        handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False)
        self.addCleanup(lambda: Path(handle.name).unlink(missing_ok=True))
        with handle:
            if isinstance(obj, str):
                handle.write(prefix + obj)
            else:
                handle.write(prefix + json.dumps(obj))
        return Path(handle.name)

    def test_sanitized_record_excludes_private_fields_and_free_text(self):
        record = parse_report(self.write_report(report()))
        encoded = json.dumps(record, ensure_ascii=False)
        for forbidden in ("private.example", "PRIVATE-DEVICE-IDENTIFIER", "PRIVATE TASK TITLE", "PRIVATE LOG DETAIL", "12, 34, 56"):
            self.assertNotIn(forbidden, encoded)
        self.assertEqual(record["signal_count"], 2)
        self.assertEqual(record["signal_intensity_max"], 0.99)
        self.assertEqual(record["distinct_signal_target_sets"], 1)
        self.assertEqual(record["duplicate_task_skips_in_recent_log"], 1)
        self.assertEqual(record["review_status"], "pending_review")
        self.assertFalse(record["synthetic"])
        self.assertFalse(record["training_eligible"])
        self.assertNotIn("task", record)

    def test_source_report_hash_is_retained_without_raw_private_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_report(report())
            record = parse_report(path)
            import hashlib
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(record["source_report_sha256"], expected)
        self.assertIn("sha256:" + expected, record["source_reference"])
        encoded = json.dumps(record, ensure_ascii=False)
        self.assertNotIn("PRIVATE-DEVICE-IDENTIFIER", encoded)

    def test_report_version_9_is_supported(self):
        record = parse_report(self.write_report(report(version=9)))
        self.assertEqual(record["report_version"], 9)

    def test_report_version_10_counts_pending_n1_traces(self):
        record = parse_report(self.write_report(report(version=10)))
        self.assertEqual(record["report_version"], 10)
        self.assertEqual(record["n1_trace_count"], 1)
        self.assertEqual(record["n1_trace_pending_review_count"], 1)
        self.assertEqual(record["n1_trace_completed_count"], 1)

    def test_non_array_n1_trace_is_rejected(self):
        row = report(version=10)
        row["memory"]["n1DecisionTrace"] = {}
        with self.assertRaisesRegex(ValueError, "n1DecisionTrace must be an array"):
            parse_report(self.write_report(row))

    def test_duplicate_reports_are_deduplicated(self):
        first = self.write_report(report())
        second = self.write_report(report())
        self.assertEqual(len(audit_reports([first, second])), 1)

    def test_distinct_reports_are_preserved(self):
        first = self.write_report(report(generated_at="2026-12-19T10:00:00Z"))
        second = self.write_report(report(generated_at="2026-12-19T11:00:00Z"))
        self.assertEqual(len(audit_reports([first, second])), 2)

    def test_unsupported_version_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported reportVersion"):
            parse_report(self.write_report(report(version=2)))

    def test_duplicate_json_keys_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            parse_report(self.write_report('{"reportVersion":1,"reportVersion":9}'))

    def test_non_finite_json_values_are_rejected(self):
        raw = json.dumps(report()).replace('"successRate": 1.0', '"successRate": NaN')
        with self.assertRaisesRegex(ValueError, "non-finite JSON constant"):
            parse_report(self.write_report(raw))

    def test_naive_timestamp_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            parse_report(self.write_report(report(generated_at="2026-12-19T10:00:00")))

    def test_malformed_model_accepted_flag_is_rejected(self):
        row = report()
        row["memory"]["signalHistory"][0]["modelAccepted"] = "true"
        with self.assertRaisesRegex(ValueError, "modelAccepted must be boolean"):
            parse_report(self.write_report(row))

    def test_unhashable_last_outcome_is_rejected_cleanly(self):
        row = report()
        row["selfModel"]["lastOutcome"] = []
        with self.assertRaisesRegex(ValueError, "lastOutcome is not a recognized status"):
            parse_report(self.write_report(row))


if __name__ == "__main__":
    unittest.main(verbosity=2)
