import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from audit_reflex_alert_trace import audit_jsonl


def sample_job(job_id="job-a", event_node="node-a", event_time="2026-01-01T00:01:00Z"):
    return {
        "job_id": job_id,
        "start_time": "2026-01-01T00:00:00Z",
        "end_time": "2026-01-01T00:05:00Z",
        "gpu_generation": "Hopper",
        "ip_status": {"node-a": "faulty", "node-b": "normal"},
        "events": [
            {"ip": event_node, "event_time": event_time, "event": "failed_to_forward"}
        ],
    }


class ReflexAlertTraceAuditTests(unittest.TestCase):
    def write_rows(self, rows):
        handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False)
        self.addCleanup(lambda: Path(handle.name).unlink(missing_ok=True))
        with handle:
            for row in rows:
                handle.write(row if isinstance(row, str) else json.dumps(row))
                handle.write("\n")
        return handle.name

    def test_valid_source_is_aggregated_without_identifiers_or_event_text(self):
        report = audit_jsonl(self.write_rows([sample_job()]))
        self.assertEqual(report["jobs"], 1)
        self.assertEqual(report["events"], 1)
        self.assertEqual(report["node_health_counts"], {"faulty": 1, "normal": 1})
        self.assertEqual(report["gpu_generation_job_counts"], {"Hopper": 1})
        self.assertEqual(report["distinct_event_types"], 1)
        self.assertNotIn("job-a", json.dumps(report))
        self.assertNotIn("node-a", json.dumps(report))
        self.assertNotIn("failed_to_forward", json.dumps(report))
        self.assertFalse(report["n1_eight_class_training_eligible"])
        self.assertEqual(report["human_review_status"], "not established by the dataset card")

    def test_duplicate_job_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate job_id"):
            audit_jsonl(self.write_rows([sample_job(), sample_job()]))

    def test_unsupported_health_label_is_rejected(self):
        row = sample_job()
        row["ip_status"]["node-a"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unsupported node-health label"):
            audit_jsonl(self.write_rows([row]))

    def test_non_string_health_label_is_rejected_cleanly(self):
        row = sample_job()
        row["ip_status"]["node-a"] = []
        with self.assertRaisesRegex(ValueError, "unsupported node-health label"):
            audit_jsonl(self.write_rows([row]))

    def test_unmatched_node_and_out_of_window_event_are_counted(self):
        row = sample_job(event_node="unmatched-node", event_time="2026-01-01T00:06:00Z")
        report = audit_jsonl(self.write_rows([row]))
        self.assertEqual(report["events_with_node_token_missing_from_job_status"], 1)
        self.assertEqual(report["events_outside_job_window"], 1)

    def test_reused_node_tokens_keep_jobs_in_one_split_component(self):
        first = sample_job(job_id="job-a")
        second = sample_job(job_id="job-b")
        second["ip_status"] = {"node-a": "faulty"}
        second["events"] = [{"ip": "node-a", "event_time": "2026-01-01T00:02:00Z", "event": "failed_to_forward"}]
        third = sample_job(job_id="job-c")
        third["ip_status"] = {"node-c": "normal"}
        third["events"] = [{"ip": "node-c", "event_time": "2026-01-01T00:03:00Z", "event": "other"}]
        report = audit_jsonl(self.write_rows([first, second, third]))
        self.assertEqual(report["job_components_linked_by_reused_node_tokens"], 2)
        self.assertEqual(report["largest_linked_job_component"], 2)
        self.assertEqual(report["split_recommendation"], "keep each linked job component in one split")

    def test_duplicate_json_keys_are_rejected(self):
        raw = '{"job_id":"a","job_id":"b"}'
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            audit_jsonl(self.write_rows([raw]))

    def test_empty_dataset_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "dataset is empty"):
            audit_jsonl(self.write_rows([]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
