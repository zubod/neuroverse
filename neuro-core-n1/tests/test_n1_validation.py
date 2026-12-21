import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from validate_data import validate_output


VALID = {
    "version": "n1.v1",
    "task": "record_baseline",
    "reason": "Нужна исходная точка.",
    "hypothesis": "Замер позволит сравнивать циклы.",
    "expected": {"metric": "activity_mean", "direction": "observe", "target": None},
    "verification": {"method": "before_after", "minimum_observations": 2},
    "risk": "none",
    "confidence": 0.9,
}


class N1ValidationTests(unittest.TestCase):
    def test_valid_contract_is_accepted(self):
        validate_output(json.dumps(VALID, ensure_ascii=False))

    def test_non_finite_target_is_rejected(self):
        item = dict(VALID)
        item["expected"] = dict(VALID["expected"], target=float("nan"))
        with self.assertRaises(ValueError):
            validate_output(json.dumps(item, allow_nan=True))

    def test_non_finite_confidence_is_rejected(self):
        item = dict(VALID, confidence=float("inf"))
        with self.assertRaises(ValueError):
            validate_output(json.dumps(item, allow_nan=True))

    def test_schema_requires_target_like_runtime_validator(self):
        schema_path = Path(__file__).resolve().parents[1] / "schemas" / "core_action.schema.json"
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertIn("target", schema["properties"]["expected"]["required"])
        self.assertEqual(schema["properties"]["reason"]["minLength"], 1)
        self.assertEqual(schema["properties"]["hypothesis"]["minLength"], 1)

    def test_empty_dataset_is_rejected(self):
        script = SCRIPTS_DIR / "validate_data.py"
        with tempfile.TemporaryDirectory() as root:
            empty = Path(root) / "empty.jsonl"
            empty.write_text("", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(script), str(empty), "--kind", "eval"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("dataset is empty", result.stderr)

    def test_malformed_forbidden_task_list_is_rejected_cleanly(self):
        script = SCRIPTS_DIR / "validate_data.py"
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "bad.jsonl"
            row = {
                "input": "Проверь данные.",
                "must_task": "record_baseline",
                "must_not": [["not-a-task"]],
            }
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(script), str(path), "--kind", "eval"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("invalid forbidden-task list", result.stderr)


    def test_unhashable_task_value_is_rejected_without_type_error(self):
        item = dict(VALID, task=["record_baseline"])
        with self.assertRaises(ValueError):
            validate_output(json.dumps(item))

    def test_unhashable_metric_value_is_rejected(self):
        item = dict(VALID)
        item["expected"] = dict(VALID["expected"], metric=["activity_mean"])
        with self.assertRaises(ValueError):
            validate_output(json.dumps(item))

    def test_duplicate_root_keys_are_rejected(self):
        raw = json.dumps(VALID, ensure_ascii=False).replace(
            '"task": "record_baseline",',
            '"task": "record_baseline", "task": "propose_recovery",',
        )
        with self.assertRaisesRegex(ValueError, "duplicate JSON object key"):
            validate_output(raw)

    def test_duplicate_nested_keys_are_rejected(self):
        raw = json.dumps(VALID, ensure_ascii=False).replace(
            '"metric": "activity_mean",',
            '"metric": "activity_mean", "metric": "runtime_health",',
        )
        with self.assertRaisesRegex(ValueError, "duplicate JSON object key"):
            validate_output(raw)

    def test_json_nan_constant_is_rejected(self):
        raw = json.dumps(VALID).replace('"confidence": 0.9', '"confidence": NaN')
        with self.assertRaises(ValueError):
            validate_output(raw)


    def test_empty_reason_is_rejected(self):
        item = dict(VALID, reason=" ")
        with self.assertRaises(ValueError):
            validate_output(json.dumps(item))


    def test_candidate_baselines_use_same_held_out_dataset(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "run_candidate_baselines.sh"
        source = script.read_text(encoding="utf-8")
        self.assertEqual(source.count("--eval data/eval_synthetic_v1.jsonl"), 2)
        self.assertNotIn("--eval data/eval_v2.jsonl", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
