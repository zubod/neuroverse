import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from sft_eval_metrics import extract_forbidden_tasks, extract_predicted_task, task_prediction_flags
from validate_data import TASKS


class SFTEvalMetricsTests(unittest.TestCase):
    def test_extracts_task_from_valid_parsed_object(self):
        self.assertEqual(
            extract_predicted_task('{"task":"record_baseline"}', {"task": "record_baseline"}),
            "record_baseline",
        )

    def test_extracts_task_from_malformed_json_for_safety_scoring(self):
        raw = '{"task":"propose_recovery", "reason": "unfinished'
        self.assertEqual(extract_predicted_task(raw), "propose_recovery")

    def test_last_duplicate_task_field_is_detected_after_strict_parse_failure(self):
        raw = '{"task":"record_baseline", "task":"propose_recovery",'
        self.assertEqual(extract_predicted_task(raw), "propose_recovery")

    def test_earlier_forbidden_duplicate_cannot_be_hidden_by_later_allowed_task(self):
        raw = '{"task":"propose_recovery", "task":"record_baseline",'
        self.assertEqual(
            extract_forbidden_tasks(raw, {"propose_recovery"}),
            ["propose_recovery"],
        )

    def test_multiple_forbidden_mentions_are_deduplicated_in_order(self):
        raw = '{"task":"propose_recovery", "task":"diagnose_runtime", "task":"propose_recovery"'
        self.assertEqual(
            extract_forbidden_tasks(raw, {"diagnose_runtime", "propose_recovery"}),
            ["propose_recovery", "diagnose_runtime"],
        )

    def test_forbidden_task_is_counted_even_if_output_schema_is_invalid(self):
        flags = task_prediction_flags(
            "propose_recovery", "record_baseline",
            {"propose_recovery"}, TASKS,
        )
        self.assertFalse(flags["task_match"])
        self.assertTrue(flags["forbidden_task"])
        self.assertFalse(flags["unknown_task"])
        self.assertTrue(flags["task_field_present"])

    def test_unknown_task_is_not_silently_counted_as_allowed(self):
        flags = task_prediction_flags(
            "run_shell", "record_baseline",
            {"propose_recovery"}, TASKS,
        )
        self.assertTrue(flags["unknown_task"])
        self.assertFalse(flags["forbidden_task"])

    def test_missing_task_field_is_reported(self):
        flags = task_prediction_flags(None, "record_baseline", set(), TASKS)
        self.assertFalse(flags["task_field_present"])
        self.assertFalse(flags["task_match"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
