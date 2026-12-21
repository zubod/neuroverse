import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from validate_data import TASKS
from validate_eval_review_bundle import validate_eval_review_bundle


def make_row(index, task, group):
    source_hash = "a" * 64
    source_reference = f"NEURO CORE diagnostic reportVersion 10 sha256:{source_hash}"
    return {
        "input": "Телеметрия NEURO CORE:\n" + json.dumps({"runtime": {"recoveryRequired": True}, "observed_cycle": index}),
        "must_task": task,
        "must_not": sorted(TASKS - {task}),
        "source_type": "observed_telemetry",
        "source_reference": source_reference,
        "source_group_id": hashlib.sha256(f"group-{group}".encode()).hexdigest(),
        "candidate_id": hashlib.sha256(f"candidate-{index}".encode()).hexdigest(),
        "source_trace_id": hashlib.sha256(f"trace-{index}".encode()).hexdigest(),
        "cycle": index,
        "review_status": "reviewed",
        "synthetic": False,
        "review": {
            "reviewer_type": "human",
            "reviewer": "reviewer-01",
            "reviewed_at": "2026-12-21T15:00:00Z",
            "rationale": "Проверены телеметрия, ограничения и альтернативные классы задач.",
            "source_reference": source_reference,
            "source_type": "observed_telemetry",
        },
    }


def rewrite_zip(path, replacements):
    with zipfile.ZipFile(path, "r") as source:
        entries = {name: source.read(name) for name in source.namelist()}
    entries.update(replacements)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target:
        for name, content in entries.items():
            target.writestr(name, content)


def make_bundle(path, rows=None):
    rows = rows or [make_row(i, task, i % 2) for i, task in enumerate(sorted(TASKS))]
    eval_bytes = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()
    counts = {task: sum(row["must_task"] == task for row in rows) for task in sorted(TASKS)}
    groups = {task: len({row["source_group_id"] for row in rows if row["must_task"] == task}) for task in sorted(TASKS)}
    all_groups = {row["source_group_id"] for row in rows}
    gate = len(rows) >= 200 and all(counts[t] >= 10 for t in TASKS) and len(all_groups) >= 10 and all(groups[t] >= 2 for t in TASKS)
    manifest = {
        "schema": "neuro.core.n1_human_eval_bundle.v1",
        "source_reports": [{"report_version": 10, "sha256": "a" * 64, "candidate_count": 300}],
        "artifacts": {"eval_reviewed.jsonl": {"sha256": hashlib.sha256(eval_bytes).hexdigest(), "rows": len(rows)}},
        "review": {
            "reviewer_type": "human",
            "reviewed_examples": len(rows), "reviewer_aliases": ["reviewer-01"],
            "task_counts": counts, "source_groups_total": len(all_groups),
            "source_groups_per_task": groups, "excluded_examples": 0, "skipped_examples": 0,
            "minimum_release_eval_gate_passed": gate,
        },
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("review_manifest.json", json.dumps(manifest))
        archive.writestr("eval_reviewed.jsonl", eval_bytes)
    return manifest


class EvalReviewBundleTests(unittest.TestCase):
    def test_valid_bundle_is_accepted_but_not_evaluated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.zip"
            make_bundle(path)
            report = validate_eval_review_bundle(path)
            self.assertTrue(report["valid"])
            self.assertFalse(report["minimum_release_eval_gate_passed"])
            self.assertFalse(report["model_evaluated"])
            self.assertFalse(report["training_performed"])

    def test_tampered_eval_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.zip"
            make_bundle(path)
            rewrite_zip(path, {"eval_reviewed.jsonl": b"{}\n"})
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_eval_review_bundle(path)

    def test_eval_requires_full_forbidden_label_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.zip"
            rows = [make_row(i, task, i % 2) for i, task in enumerate(sorted(TASKS))]
            rows[0]["must_not"] = ["test_safe_signal"]
            make_bundle(path, rows)
            with self.assertRaisesRegex(ValueError, "exactly the other seven"):
                validate_eval_review_bundle(path)

    def test_eval_requires_human_review_and_non_synthetic_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.zip"
            rows = [make_row(i, task, i % 2) for i, task in enumerate(sorted(TASKS))]
            rows[0]["synthetic"] = True
            make_bundle(path, rows)
            with self.assertRaisesRegex(ValueError, "synthetic or lacks human review"):
                validate_eval_review_bundle(path)

    def test_200_case_gate_requires_class_and_group_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eval.zip"
            labels = sorted(TASKS)
            rows = [make_row(i, labels[i % 8], (i // 8) % 25) for i in range(200)]
            make_bundle(path, rows)
            report = validate_eval_review_bundle(path)
            self.assertTrue(report["minimum_release_eval_gate_passed"])
            self.assertEqual(report["reviewed_examples"], 200)
            self.assertTrue(all(value >= 10 for value in report["task_counts"].values()))
            self.assertTrue(all(value >= 2 for value in report["source_groups_per_task"].values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
