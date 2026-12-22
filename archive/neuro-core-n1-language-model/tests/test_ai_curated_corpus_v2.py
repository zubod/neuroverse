import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from classifier_data import group_aware_split
from sft_data import load_rows
from sft_eval_data import load_eval_rows
from validate_data import TASKS


class AICuratedCorpusV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_path = ROOT / "data" / "ai_curated" / "train_ai_reviewed_v2.jsonl"
        cls.eval_path = ROOT / "data" / "ai_curated" / "eval_ai_reviewed_v1.jsonl"
        cls.train = load_rows(cls.train_path, allow_ai_reviewed=True)
        cls.evaluation, cls.evaluation_human_reviewed = load_eval_rows(
            cls.eval_path, allow_ai_reviewed=True
        )

    def test_training_corpus_is_balanced_and_has_expanded_target_diversity(self):
        self.assertEqual(len(self.train), 96)
        self.assertEqual(Counter(row["task"] for row in self.train), {task: 12 for task in TASKS})
        raw = [json.loads(line) for line in self.train_path.read_text(encoding="utf-8").splitlines()]
        for task in TASKS:
            rows = [row for row in raw if json.loads(row["messages"][2]["content"])["task"] == task]
            targets = [json.loads(row["messages"][2]["content"]) for row in rows]
            self.assertEqual(len({row["source_group_id"] for row in rows}), 8)
            self.assertGreaterEqual(len({target["reason"] for target in targets}), 8)
            self.assertGreaterEqual(len({target["hypothesis"] for target in targets}), 8)

    def test_positive_signal_examples_have_permission_safe_targets_and_baseline(self):
        raw = [json.loads(line) for line in self.train_path.read_text(encoding="utf-8").splitlines()]
        positive = [
            row for row in raw
            if row["candidate_id"].startswith("ai-train-v2-test_safe_signal-")
            and json.loads(row["messages"][2]["content"])["expected"]["direction"] == "increase"
        ]
        self.assertEqual(len(positive), 2)
        for row in positive:
            prompt = row["messages"][1]["content"].casefold()
            self.assertTrue("разреш" in prompt or "соглас" in prompt)
            self.assertTrue("baseline" in prompt or "исходный activity_mean" in prompt)
            self.assertTrue("три" in prompt or "узлы 5, 6 и 7" in prompt)
            self.assertTrue("0.10" in prompt or "0.20" in prompt)

    def test_training_and_evaluation_prompts_and_groups_are_disjoint(self):
        raw_train = [json.loads(line) for line in self.train_path.read_text(encoding="utf-8").splitlines()]
        raw_eval = [json.loads(line) for line in self.eval_path.read_text(encoding="utf-8").splitlines()]
        normalize = lambda value: " ".join(value.split()).casefold()
        train_prompts = {normalize(row["messages"][1]["content"]) for row in raw_train}
        eval_prompts = {normalize(row["input"]) for row in raw_eval}
        self.assertFalse(train_prompts & eval_prompts)
        self.assertFalse(
            {row["source_group_id"] for row in raw_train}
            & {row["source_group_id"] for row in raw_eval}
        )

    def test_source_group_split_keeps_all_tasks_in_both_partitions(self):
        train_indices, validation_indices = group_aware_split(
            self.train, sorted(TASKS), validation_fraction=0.2, seed=17,
            min_train_per_class=2, min_validation_per_class=1
        )
        training = [self.train[index] for index in train_indices]
        validation = [self.train[index] for index in validation_indices]
        self.assertEqual({row["task"] for row in training}, TASKS)
        self.assertEqual({row["task"] for row in validation}, TASKS)
        self.assertFalse(
            {row["source_group_id"] for row in training}
            & {row["source_group_id"] for row in validation}
        )

    def test_all_rows_remain_explicitly_ai_authored_and_not_human_reviewed(self):
        raw_train = [json.loads(line) for line in self.train_path.read_text(encoding="utf-8").splitlines()]
        raw_eval = [json.loads(line) for line in self.eval_path.read_text(encoding="utf-8").splitlines()]
        for row in raw_train + raw_eval:
            self.assertIs(row["synthetic"], True)
            self.assertEqual(row["review_status"], "ai_reviewed")
            self.assertEqual(row["source_type"], "ai_authored")
            self.assertEqual(row["review"]["reviewer_type"], "ai")
        self.assertFalse(self.evaluation_human_reviewed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
