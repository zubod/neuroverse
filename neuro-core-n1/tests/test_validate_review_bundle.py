import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from classifier_prompt import SYSTEM_PROMPT
from validate_review_bundle import validate_review_bundle


TASKS = [
    "record_baseline", "inspect_low_activity_nodes", "test_safe_signal",
    "inspect_ecosystem_balance", "compare_forecast", "diagnose_runtime",
    "propose_recovery", "summarize_cycle",
]


def make_row(index, task, group):
    output = {
        "version": "n1.v1", "task": task,
        "reason": "Проверка выбранной задачи по телеметрии.",
        "hypothesis": "Измерение подтвердит ожидаемое изменение состояния.",
        "expected": {"metric": "activity_mean", "direction": "observe", "target": None},
        "verification": {"method": "before_after", "minimum_observations": 1},
        "risk": "low", "confidence": 0.75,
    }
    source_hash = ("a" if index % 2 == 0 else "b") * 64
    source_reference = f"NEURO CORE diagnostic reportVersion 10 sha256:{source_hash}"
    return {
        "schema": "neuro.core.n1_training_row.v1",
        "task": task,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Телеметрия NEURO CORE:\n{}"},
            {"role": "assistant", "content": json.dumps(output, ensure_ascii=False)},
        ],
        "source_type": "observed_telemetry",
        "source_reference": source_reference,
        "source_group_id": hashlib.sha256(f"group-{group}".encode()).hexdigest(),
        "source_trace_id": hashlib.sha256(f"trace-{index}".encode()).hexdigest(),
        "candidate_id": hashlib.sha256(f"candidate-{index}".encode()).hexdigest(),
        "cycle": index,
        "review_status": "reviewed",
        "synthetic": False,
        "review": {
            "reviewer_type": "human",
            "reviewer": "reviewer-01",
            "reviewed_at": "2026-12-21T15:00:00Z",
            "rationale": "Поля телеметрии проверены, альтернативные классы менее обоснованы.",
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
    rows = rows or [make_row(i, task, i % 2) for i, task in enumerate(TASKS)]
    train = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows).encode()
    report_hash = "a" * 64
    counts = {task: sum(row["task"] == task for row in rows) for task in TASKS}
    groups = {task: len({row["source_group_id"] for row in rows if row["task"] == task}) for task in TASKS}
    gate = len(rows) >= 40 and all(counts[t] >= 3 and groups[t] >= 3 for t in TASKS)
    manifest = {
        "schema": "neuro.core.n1_human_review_bundle.v1",
        "source_reports": [
            {"sha256": "a" * 64, "report_version": 10, "candidate_count": 150},
            {"sha256": "b" * 64, "report_version": 10, "candidate_count": 150},
        ],
        "artifacts": {"train_reviewed.jsonl": {"sha256": hashlib.sha256(train).hexdigest(), "rows": len(rows)}},
        "review": {
            "reviewer_type": "human",
            "reviewed_examples": len(rows), "reviewer_aliases": ["reviewer-01"],
            "task_counts": counts, "source_groups_per_task": groups,
            "initial_training_gate_passed": gate,
            "excluded_examples": 0, "skipped_examples": 0,
        },
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("review_manifest.json", json.dumps(manifest))
        archive.writestr("train_reviewed.jsonl", train)
    return train


class ReviewBundleValidationTests(unittest.TestCase):
    def test_valid_bundle_is_accepted_but_not_trained(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bundle.zip"
            make_bundle(path)
            report = validate_review_bundle(path)
            self.assertTrue(report["valid"])
            self.assertFalse(report["eligible_for_initial_research_training"])
            self.assertFalse(report["training_performed"])

    def test_tampered_training_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bundle.zip"
            make_bundle(path)
            rewrite_zip(path, {"train_reviewed.jsonl": b"{}\n"})
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                validate_review_bundle(path)

    def test_pending_or_synthetic_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bundle.zip"
            rows = [make_row(i, task, i % 2) for i, task in enumerate(TASKS)]
            rows[0]["synthetic"] = True
            make_bundle(path, rows)
            with self.assertRaisesRegex(ValueError, "synthetic"):
                validate_review_bundle(path)

    def test_manifest_task_counts_must_match_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bundle.zip"
            make_bundle(path)
            with zipfile.ZipFile(path, "r") as archive:
                manifest = json.loads(archive.read("review_manifest.json"))
            manifest["review"]["task_counts"]["record_baseline"] = 99
            rewrite_zip(path, {"review_manifest.json": json.dumps(manifest).encode()})
            with self.assertRaisesRegex(ValueError, "SHA-256|task_counts"):
                validate_review_bundle(path)

    def test_full_initial_gate_requires_40_rows_and_three_groups_per_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bundle.zip"
            rows = [make_row(i, TASKS[i % len(TASKS)], (i // len(TASKS)) % 3) for i in range(40)]
            make_bundle(path, rows)
            report = validate_review_bundle(path)
            self.assertTrue(report["eligible_for_initial_research_training"])
            self.assertEqual(report["reviewed_examples"], 40)
            self.assertTrue(all(value >= 3 for value in report["source_groups_per_task"].values()))

    def test_manifest_excluded_and_skipped_counts_are_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bundle.zip"
            make_bundle(path)
            with zipfile.ZipFile(path, "r") as archive:
                manifest = json.loads(archive.read("review_manifest.json"))
            manifest["review"]["skipped_examples"] = 1
            rewrite_zip(path, {"review_manifest.json": json.dumps(manifest).encode()})
            with self.assertRaisesRegex(ValueError, "skipped_examples"):
                validate_review_bundle(path)

    def test_duplicate_candidate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bundle.zip"
            rows = [make_row(i, task, i % 2) for i, task in enumerate(TASKS)]
            rows[1]["candidate_id"] = rows[0]["candidate_id"]
            make_bundle(path, rows)
            with self.assertRaisesRegex(ValueError, "duplicate candidate_id"):
                validate_review_bundle(path)


if __name__ == "__main__":
    unittest.main()
