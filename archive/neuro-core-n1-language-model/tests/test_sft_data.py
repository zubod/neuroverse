import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from classifier_prompt import SYSTEM_PROMPT as CANONICAL_SYSTEM_PROMPT
from sft_data import SYSTEM_PROMPT, load_rows


def make_row(**overrides):
    row = {
        "synthetic": False,
        "review_status": "reviewed",
        "source_reference": "source-record-1",
        "source_type": "human_authored",
        "review": {
            "reviewer_type": "human",
            "reviewer": "reviewer-1",
            "reviewed_at": "2026-12-21T12:00:00Z",
            "rationale": "Independently checked source and label.",
            "source_reference": "source-record-1",
            "source_type": "human_authored",
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Нужно зафиксировать исходную активность до эксперимента."},
            {"role": "assistant", "content": json.dumps({
                "version": "n1.v1",
                "task": "record_baseline",
                "reason": "Нет подтверждённого исходного замера.",
                "hypothesis": "Наблюдение создаст точку сравнения.",
                "expected": {"metric": "activity_mean", "direction": "observe", "target": None},
                "verification": {"method": "before_after", "minimum_observations": 2},
                "risk": "none",
                "confidence": 0.9,
            }, ensure_ascii=False)},
        ],
    }
    row.update(overrides)
    return row


class SFTDataTests(unittest.TestCase):
    def test_sft_uses_canonical_classifier_prompt(self):
        self.assertEqual(SYSTEM_PROMPT, CANONICAL_SYSTEM_PROMPT)

    def write_rows(self, rows):
        tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False)
        with tmp:
            for row in rows:
                tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        return tmp.name

    def test_audited_human_reviewed_row_is_accepted(self):
        row = make_row(source_group_id="group-1")
        rows = load_rows(self.write_rows([row]))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["task"], "record_baseline")
        self.assertEqual(rows[0]["source_group_id"], "group-1")

    def test_duplicate_training_inputs_are_rejected(self):
        first = make_row(source_group_id="group-1")
        second = make_row(source_group_id="group-2")
        with self.assertRaisesRegex(ValueError, "duplicate normalized training input"):
            load_rows(self.write_rows([first, second]))

    def test_duplicate_candidate_ids_are_rejected(self):
        first = make_row(source_group_id="group-1", candidate_id="candidate-1")
        second = make_row(source_group_id="group-2", candidate_id="candidate-1")
        second["messages"][1]["content"] = "Другой независимый запрос для обучения."
        with self.assertRaisesRegex(ValueError, "duplicate candidate_id"):
            load_rows(self.write_rows([first, second]))

    def test_duplicate_trace_within_source_group_is_rejected(self):
        first = make_row(source_group_id="group-1", source_trace_id="trace-1")
        second = make_row(source_group_id="group-1", source_trace_id="trace-1")
        second["messages"][1]["content"] = "Другой запрос из того же источника."
        with self.assertRaisesRegex(ValueError, "duplicate source trace"):
            load_rows(self.write_rows([first, second]))

    def test_duplicate_jsonl_metadata_keys_are_rejected(self):
        tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False)
        with tmp:
            tmp.write('{"synthetic": false, "synthetic": true}\\n')
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        with self.assertRaisesRegex(ValueError, "duplicate JSON object key"):
            load_rows(tmp.name)

    def test_legacy_seed_requires_explicit_smoke_opt_in(self):
        legacy = make_row()
        for key in ("synthetic", "review_status", "review"):
            legacy.pop(key)
        path = self.write_rows([legacy])
        with self.assertRaisesRegex(ValueError, "lacks human review provenance"):
            load_rows(path)
        self.assertEqual(len(load_rows(path, allow_legacy=True)), 1)

    def test_ai_expert_review_does_not_count_as_human_review(self):
        row = make_row()
        row["review"]["reviewer_type"] = "ai_expert"
        with self.assertRaisesRegex(ValueError, "AI expert review is not human review"):
            load_rows(self.write_rows([row]))

    def test_ai_reviewed_generated_row_requires_opt_in_and_is_accepted_explicitly(self):
        row = make_row(
            synthetic=True,
            review_status="ai_reviewed",
            source_type="ai_authored",
            source_reference="ai-authored-batch-2026-12-22",
            source_group_id="ai-train-group-1",
        )
        row["review"] = {
            "reviewer_type": "ai",
            "reviewer": "OpenAI-ChatGPT",
            "reviewed_at": "2026-12-22T00:00:00Z",
            "rationale": "Проверены соответствие задачи телеметрии, корректность ожидания и безопасные границы действия.",
            "source_reference": "ai-authored-batch-2026-12-22",
            "source_type": "ai_authored",
        }
        path = self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "explicit --allow-ai-reviewed"):
            load_rows(path)
        rows = load_rows(path, allow_ai_reviewed=True)
        self.assertEqual(rows[0]["task"], "record_baseline")

    def test_synthetic_rows_are_rejected_even_with_legacy_opt_in(self):
        synthetic = make_row(synthetic=True, review_status="pending_review")
        with self.assertRaisesRegex(ValueError, "synthetic or pending-review"):
            load_rows(self.write_rows([synthetic]), allow_legacy=True)

    def test_invalid_assistant_json_is_rejected(self):
        row = make_row()
        row["messages"][2]["content"] = "not json"
        with self.assertRaisesRegex(ValueError, "invalid assistant target"):
            load_rows(self.write_rows([row]))

    def test_unexpected_system_prompt_is_rejected(self):
        row = make_row()
        row["messages"][0]["content"] = "other prompt"
        with self.assertRaisesRegex(ValueError, "unexpected system prompt"):
            load_rows(self.write_rows([row]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
