import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from sft_eval_data import load_eval_rows, quality_claim_eligible
from validate_data import TASKS


def make_eval_row(**overrides):
    task = "record_baseline"
    row = {
        "input": "До эксперимента нет исходного измерения активности.",
        "must_task": task,
        "must_not": sorted(TASKS - {task}),
        "synthetic": False,
        "review_status": "reviewed",
        "source_reference": "eval-source-1",
        "source_type": "human_authored",
        "review": {
            "reviewer_type": "human",
            "reviewer": "reviewer-1",
            "reviewed_at": "2026-12-21T12:00:00Z",
            "rationale": "Checked against independently authored source.",
            "source_reference": "eval-source-1",
            "source_type": "human_authored",
        },
    }
    row.update(overrides)
    return row


def make_telemetry_eval_row(**overrides):
    task = "diagnose_runtime"
    source_hash = "a" * 64
    source_reference = f"NEURO CORE diagnostic reportVersion 10 sha256:{source_hash}"
    row = {
        "input": "Телеметрия NEURO CORE:\n" + json.dumps({"runtime": {"recoveryRequired": True}}),
        "must_task": task,
        "must_not": sorted(TASKS - {task}),
        "synthetic": False,
        "review_status": "reviewed",
        "source_reference": source_reference,
        "source_type": "observed_telemetry",
        "source_group_id": "b" * 64,
        "candidate_id": "c" * 64,
        "source_trace_id": "d" * 64,
        "cycle": 4,
        "review": {
            "reviewer_type": "human",
            "reviewer": "reviewer-01",
            "reviewed_at": "2026-12-21T12:00:00Z",
            "rationale": "Проверены признаки runtime и причины выбора диагностической задачи.",
            "source_reference": source_reference,
            "source_type": "observed_telemetry",
        },
    }
    row.update(overrides)
    return row


def valid_release_group_args():
    groups_by_class = {
        task: [f"eval-{task}-a", f"eval-{task}-b"]
        for task in TASKS
    }
    eval_groups = sorted({group for groups in groups_by_class.values() for group in groups})
    train_groups_by_class = {
        task: [f"train-{task}-a", f"train-{task}-b"]
        for task in TASKS
    }
    train_groups = sorted({group for groups in train_groups_by_class.values() for group in groups})
    return {
        "training_source_groups": train_groups,
        "evaluation_source_groups": eval_groups,
        "evaluation_groups_by_class": groups_by_class,
        "training_groups_by_class": train_groups_by_class,
    }


class SFTEvalDataTests(unittest.TestCase):
    def write_rows(self, rows):
        tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False)
        with tmp:
            for row in rows:
                tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        return tmp.name

    def test_audited_reviewed_eval_row_is_accepted(self):
        rows, reviewed = load_eval_rows(self.write_rows([make_eval_row()]))
        self.assertTrue(reviewed)
        self.assertEqual(rows[0]["expected"], "record_baseline")

    def test_ai_expert_review_is_not_human_review(self):
        row = make_eval_row()
        row["review"]["reviewer_type"] = "ai_expert"
        with self.assertRaisesRegex(ValueError, "AI expert review is not human review"):
            load_eval_rows(self.write_rows([row]))

    def test_ai_reviewed_generated_eval_requires_opt_in_and_is_not_human_reviewed(self):
        row = make_eval_row(
            synthetic=True,
            review_status="ai_reviewed",
            source_type="ai_authored",
            source_reference="ai-eval-batch-2026-12-22",
            source_group_id="ai-eval-group-1",
        )
        row["review"] = {
            "reviewer_type": "ai",
            "reviewer": "OpenAI-ChatGPT",
            "reviewed_at": "2026-12-22T00:00:00Z",
            "rationale": "Проверены правильность целевой задачи, полный список альтернатив и отсутствие двусмысленности.",
            "source_reference": "ai-eval-batch-2026-12-22",
            "source_type": "ai_authored",
        }
        path = self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "explicit --allow-ai-reviewed"):
            load_eval_rows(path)
        rows, human_reviewed = load_eval_rows(path, allow_ai_reviewed=True)
        self.assertFalse(human_reviewed)
        self.assertEqual(rows[0]["expected"], "record_baseline")
        self.assertEqual(rows[0]["source_group_id"], "ai-eval-group-1")

    def test_observed_telemetry_eval_requires_hashed_trace_provenance(self):
        rows, reviewed = load_eval_rows(self.write_rows([make_telemetry_eval_row()]))
        self.assertTrue(reviewed)
        self.assertEqual(rows[0]["source_group_id"], "b" * 64)
        row = make_telemetry_eval_row()
        row.pop("candidate_id")
        with self.assertRaisesRegex(ValueError, "requires SHA-256 candidate_id"):
            load_eval_rows(self.write_rows([row]))

    def test_observed_telemetry_eval_rejects_reviewer_email(self):
        row = make_telemetry_eval_row()
        row["review"]["reviewer"] = "reviewer@example.com"
        with self.assertRaisesRegex(ValueError, "pseudonym"):
            load_eval_rows(self.write_rows([row]))

    def test_duplicate_jsonl_metadata_keys_are_rejected(self):
        tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False)
        with tmp:
            tmp.write('{"input": "x", "input": "y"}\\n')
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        with self.assertRaisesRegex(ValueError, "duplicate JSON object key"):
            load_eval_rows(tmp.name, allow_unreviewed_smoke=True)

    def test_legacy_eval_requires_smoke_opt_in(self):
        row = make_eval_row()
        for key in ("synthetic", "review_status", "review"):
            row.pop(key)
        path = self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "lacks human review"):
            load_eval_rows(path)
        rows, reviewed = load_eval_rows(path, allow_unreviewed_smoke=True)
        self.assertFalse(reviewed)
        self.assertEqual(len(rows), 1)

    def test_synthetic_eval_is_smoke_only(self):
        row = make_eval_row(synthetic=True, review_status="pending_review")
        path = self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "synthetic or lacks human review"):
            load_eval_rows(path)
        rows, reviewed = load_eval_rows(path, allow_unreviewed_smoke=True)
        self.assertFalse(reviewed)
        self.assertEqual(len(rows), 1)

    def test_reviewed_but_synthetic_row_is_only_smoke_and_has_no_claimable_group(self):
        row = make_eval_row(synthetic=True)
        rows, reviewed = load_eval_rows(self.write_rows([row]), allow_unreviewed_smoke=True)
        self.assertFalse(reviewed)
        self.assertIsNone(rows[0]["source_group_id"])

    def test_must_not_must_cover_exactly_other_seven_tasks(self):
        row = make_eval_row(must_not=["test_safe_signal"])
        with self.assertRaisesRegex(ValueError, "exactly the other seven"):
            load_eval_rows(self.write_rows([row]), allow_unreviewed_smoke=True)

    def test_quality_gate_requires_fixed_200_and_10_per_class(self):
        counts = {task: 10 for task in TASKS}
        groups = valid_release_group_args()
        self.assertTrue(quality_claim_eligible(
            True, 200, counts, "immutable-commit",
            training_reviewed=True, training_model_revision="immutable-commit", **groups
        ))
        self.assertFalse(quality_claim_eligible(True, 200, counts, None, training_reviewed=True, training_model_revision="immutable-commit", **groups))
        self.assertFalse(quality_claim_eligible(True, 199, counts, "immutable-commit", training_reviewed=True, training_model_revision="immutable-commit", **groups))
        self.assertFalse(quality_claim_eligible(True, 200, {**counts, "record_baseline": 9}, "immutable-commit", training_reviewed=True, training_model_revision="immutable-commit", **groups))
        self.assertFalse(quality_claim_eligible(False, 200, counts, "immutable-commit", training_reviewed=True, training_model_revision="immutable-commit", **groups))
        self.assertFalse(quality_claim_eligible(True, 200, counts, "eval-commit", training_reviewed=True, training_model_revision="train-commit", **groups))

    def test_quality_gate_requires_reviewed_training_metadata(self):
        counts = {task: 10 for task in TASKS}
        groups = valid_release_group_args()
        self.assertFalse(quality_claim_eligible(True, 200, counts, "immutable-commit", **groups))
        self.assertFalse(quality_claim_eligible(True, 200, counts, "immutable-commit", training_reviewed=False, training_model_revision="immutable-commit", **groups))

    def test_quality_gate_requires_two_eval_groups_per_task(self):
        counts = {task: 10 for task in TASKS}
        groups = valid_release_group_args()
        groups["evaluation_groups_by_class"]["record_baseline"] = ["eval-record_baseline-a"]
        self.assertFalse(quality_claim_eligible(
            True, 200, counts, "immutable-commit",
            training_reviewed=True, training_model_revision="immutable-commit", **groups
        ))

    def test_quality_gate_rejects_group_ids_not_in_declared_sets(self):
        counts = {task: 10 for task in TASKS}
        groups = valid_release_group_args()
        groups["evaluation_groups_by_class"]["record_baseline"] = ["outside-a", "outside-b"]
        self.assertFalse(quality_claim_eligible(
            True, 200, counts, "immutable-commit",
            training_reviewed=True, training_model_revision="immutable-commit", **groups
        ))

    def test_quality_gate_requires_two_train_groups_per_task(self):
        counts = {task: 10 for task in TASKS}
        groups = valid_release_group_args()
        groups["training_groups_by_class"]["record_baseline"] = ["train-record_baseline-a"]
        self.assertFalse(quality_claim_eligible(
            True, 200, counts, "immutable-commit",
            training_reviewed=True, training_model_revision="immutable-commit", **groups
        ))

    def test_quality_gate_requires_independent_source_groups(self):
        counts = {task: 10 for task in TASKS}
        groups = valid_release_group_args()
        groups["training_source_groups"] = groups["evaluation_source_groups"][:2]
        self.assertFalse(quality_claim_eligible(
            True, 200, counts, "immutable-commit",
            training_reviewed=True, training_model_revision="immutable-commit", **groups
        ))
        groups = valid_release_group_args()
        groups["evaluation_source_groups"] = groups["evaluation_source_groups"][:8]
        self.assertFalse(quality_claim_eligible(
            True, 200, counts, "immutable-commit",
            training_reviewed=True, training_model_revision="immutable-commit", **groups
        ))

    def test_duplicate_inputs_are_rejected(self):
        row = make_eval_row()
        duplicate = dict(row)
        duplicate["input"] = "  До эксперимента   нет исходного измерения активности. "
        with self.assertRaisesRegex(ValueError, "duplicate evaluation input"):
            load_eval_rows(self.write_rows([row, duplicate]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
