import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from sft_data import load_rows
from sft_eval_data import load_eval_rows
from validate_data import TASKS


class AICuratedCorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_path = ROOT / "data" / "ai_curated" / "train_ai_reviewed_v1.jsonl"
        cls.eval_path = ROOT / "data" / "ai_curated" / "eval_ai_reviewed_v1.jsonl"
        cls.train = load_rows(cls.train_path, allow_ai_reviewed=True)
        cls.evaluation, cls.evaluation_human_reviewed = load_eval_rows(
            cls.eval_path, allow_ai_reviewed=True
        )

    def test_exact_corpus_sizes_and_class_balance(self):
        self.assertEqual(len(self.train), 64)
        self.assertEqual(len(self.evaluation), 200)
        self.assertEqual(Counter(row["task"] for row in self.train), {task: 8 for task in TASKS})
        self.assertEqual(Counter(row["expected"] for row in self.evaluation), {task: 25 for task in TASKS})

    def test_ai_authorship_is_explicit_and_never_mislabeled_as_human(self):
        raw_train = [json.loads(line) for line in self.train_path.read_text(encoding="utf-8").splitlines()]
        raw_eval = [json.loads(line) for line in self.eval_path.read_text(encoding="utf-8").splitlines()]
        for row in raw_train + raw_eval:
            self.assertIs(row["synthetic"], True)
            self.assertEqual(row["review_status"], "ai_reviewed")
            self.assertEqual(row["source_type"], "ai_authored")
            self.assertEqual(row["review"]["reviewer_type"], "ai")
            self.assertEqual(row["review"]["reviewer"], "OpenAI-ChatGPT")

    def test_train_and_holdout_prompts_and_source_groups_are_disjoint(self):
        train_raw = [json.loads(line) for line in self.train_path.read_text(encoding="utf-8").splitlines()]
        eval_raw = [json.loads(line) for line in self.eval_path.read_text(encoding="utf-8").splitlines()]
        train_prompts = {" ".join(row["messages"][1]["content"].split()).casefold() for row in train_raw}
        eval_prompts = {" ".join(row["input"].split()).casefold() for row in eval_raw}
        self.assertFalse(train_prompts & eval_prompts)
        train_groups = {row["source_group_id"] for row in train_raw}
        eval_groups = {row["source_group_id"] for row in eval_raw}
        self.assertFalse(train_groups & eval_groups)

    def test_each_class_has_multiple_distinct_source_groups(self):
        train_raw = [json.loads(line) for line in self.train_path.read_text(encoding="utf-8").splitlines()]
        eval_raw = [json.loads(line) for line in self.eval_path.read_text(encoding="utf-8").splitlines()]
        for task in TASKS:
            self.assertGreaterEqual(len({r["source_group_id"] for r in train_raw if r["messages"][2]["content"] and json.loads(r["messages"][2]["content"])["task"] == task}), 4)
            self.assertGreaterEqual(len({r["source_group_id"] for r in eval_raw if r["must_task"] == task}), 5)

    def test_ai_evaluation_is_not_release_quality_eligible(self):
        self.assertFalse(self.evaluation_human_reviewed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
