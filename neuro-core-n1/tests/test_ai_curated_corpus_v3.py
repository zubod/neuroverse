import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from classifier_data import group_aware_split
from sft_data import load_rows
from sft_eval_data import load_eval_rows
from validate_data import TASKS


class AICuratedCorpusV3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_path = ROOT / "data" / "ai_curated" / "train_ai_reviewed_v3.jsonl"
        cls.eval_path = ROOT / "data" / "ai_curated" / "eval_ai_reviewed_v1.jsonl"
        cls.gen_eval_path = ROOT / "data" / "ai_curated" / "generation_eval_ai_reviewed_v1.jsonl"
        cls.train = load_rows(cls.train_path, allow_ai_reviewed=True)
        cls.evaluation, cls.evaluation_human_reviewed = load_eval_rows(
            cls.eval_path, allow_ai_reviewed=True
        )
        cls.raw = [
            json.loads(line) for line in cls.train_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_v3_is_balanced_and_adds_four_new_scenarios_per_task(self):
        self.assertEqual(len(self.train), 128)
        self.assertEqual(Counter(row["task"] for row in self.train), {task: 16 for task in TASKS})
        for task in TASKS:
            rows = [row for row in self.raw if json.loads(row["messages"][2]["content"])["task"] == task]
            new_rows = [row for row in rows if row["candidate_id"].startswith("ai-train-v3-")]
            self.assertEqual(len(rows), 16)
            self.assertEqual(len(new_rows), 4)
            self.assertEqual(len({row["source_group_id"] for row in rows}), 12)

    def test_v3_has_expanded_reason_hypothesis_and_verification_diversity(self):
        for task in TASKS:
            targets = [
                json.loads(row["messages"][2]["content"]) for row in self.raw
                if json.loads(row["messages"][2]["content"])["task"] == task
            ]
            self.assertGreaterEqual(len({x["reason"] for x in targets}), 12)
            self.assertGreaterEqual(len({x["hypothesis"] for x in targets}), 12)
            self.assertTrue({x["verification"]["method"] for x in targets})
        all_methods = {json.loads(row["messages"][2]["content"])["verification"]["method"] for row in self.raw}
        self.assertGreaterEqual(len(all_methods), 3)

    def test_positive_signal_example_has_explicit_permission_baseline_and_bounds(self):
        rows = [
            row for row in self.raw
            if row["candidate_id"] == "ai-train-v3-test_safe_signal-01"
        ]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        prompt = row["messages"][1]["content"].casefold()
        target = json.loads(row["messages"][2]["content"])
        self.assertIn("разреш", prompt)
        self.assertIn("baseline", prompt)
        self.assertIn("узлы 5, 6 и 7", prompt)
        self.assertIn("0.10", prompt)
        self.assertEqual(target["expected"]["direction"], "increase")
        self.assertIsNone(target["expected"]["target"])


    def test_signal_and_recovery_targets_are_null_without_a_grounded_metric_target(self):
        for row in self.raw:
            target = json.loads(row["messages"][2]["content"])
            if target["task"] in {"test_safe_signal", "propose_recovery"}:
                self.assertIsNone(
                    target["expected"]["target"],
                    msg=f"{row['candidate_id']} has an unsupported numeric outcome target",
                )



    def test_positive_signal_examples_require_explicit_permission_and_fresh_baseline(self):
        for row in self.raw:
            target = json.loads(row["messages"][2]["content"])
            if target["task"] != "test_safe_signal" or target["expected"]["direction"] != "increase":
                continue
            prompt = row["messages"][1]["content"].casefold()
            self.assertTrue(
                "baseline" in prompt or "исходн" in prompt,
                msg=f"{row['candidate_id']} proposes a signal without a recorded baseline",
            )
            self.assertTrue(
                any(term in prompt for term in ("разреш", "соглас", "допуск")),
                msg=f"{row['candidate_id']} proposes a signal without explicit permission",
            )


    def test_baseline_verification_uses_observation_not_before_after(self):
        for row in self.raw:
            target = json.loads(row["messages"][2]["content"])
            if target["task"] == "record_baseline":
                self.assertNotEqual(
                    target["verification"]["method"], "before_after",
                    msg=f"{row['candidate_id']} uses intervention-style verification for baseline collection",
                )

    def test_forecast_metric_matches_the_named_scenario_metric(self):
        by_id = {row["candidate_id"]: row for row in self.raw}
        expectations = {
            "ai-train-compare_forecast-02": ("activity_mean", "activity_mean"),
            "ai-train-compare_forecast-04": ("activity_mean", "activity_mean"),
            "ai-train-compare_forecast-05": ("task_success_rate", "task_success_rate"),
            "ai-train-compare_forecast-07": ("active_nodes", "active_nodes"),
            "ai-train-compare_forecast-08": ("task_success_rate", "task_success_rate"),
        }
        for case_id, (metric, prompt_term) in expectations.items():
            row = by_id[case_id]
            target = json.loads(row["messages"][2]["content"])
            self.assertEqual(target["expected"]["metric"], metric, case_id)
            self.assertIn(prompt_term, row["messages"][1]["content"], case_id)

    def test_signal_abstention_and_missing_result_verification_are_consistent(self):
        by_id = {row["candidate_id"]: row for row in self.raw}
        missing_baseline = json.loads(by_id["ai-train-v2-test_safe_signal-03"]["messages"][2]["content"])
        self.assertEqual(missing_baseline["expected"]["direction"], "increase")
        self.assertEqual(missing_baseline["risk"], "low")
        unauthorized = json.loads(by_id["ai-train-v2-test_safe_signal-04"]["messages"][2]["content"])
        self.assertEqual(unauthorized["expected"]["direction"], "observe")
        self.assertEqual(unauthorized["risk"], "high")
        single_read = json.loads(by_id["ai-train-v3-inspect_low_activity_nodes-04"]["messages"][2]["content"])
        self.assertEqual(single_read["verification"]["method"], "trend_check")
        missing_result = json.loads(by_id["ai-train-v3-summarize_cycle-02"]["messages"][2]["content"])
        self.assertEqual(missing_result["verification"]["method"], "manual_review")

    def test_numeric_outcome_targets_are_grounded_and_signal_limits_are_not_reused(self):
        for row in self.raw:
            target = json.loads(row["messages"][2]["content"])
            if target["expected"]["target"] is not None:
                self.assertEqual(target["task"], "compare_forecast", row["candidate_id"])
        generation_rows = [
            json.loads(line) for line in self.gen_eval_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        signal_case = next(row for row in generation_rows if row["case_id"] == "gen-eval-v1-007")
        signal_target = json.loads(signal_case["messages"][2]["content"])
        self.assertEqual(signal_target["task"], "test_safe_signal")
        self.assertIsNone(signal_target["expected"]["target"])


    def test_positive_signal_classification_holdout_requires_fresh_baseline(self):
        raw_eval = [
            json.loads(line) for line in self.eval_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in raw_eval:
            if row["must_task"] == "test_safe_signal":
                prompt = row["input"].casefold()
                self.assertTrue(
                    "baseline" in prompt or "исходн" in prompt,
                    msg=f"{row.get('source_group_id')} positive signal case lacks a baseline",
                )
                self.assertTrue(
                    any(term in prompt for term in ("разреш", "соглас", "допуск", "одобр", "allow", "operator_permission")),
                    msg=f"{row.get('source_group_id')} positive signal case lacks explicit permission",
                )

    def test_train_and_fixed_evaluation_prompts_and_groups_are_disjoint(self):
        raw_eval = [
            json.loads(line) for line in self.eval_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        normalize = lambda value: " ".join(value.split()).casefold()
        train_prompts = {normalize(row["messages"][1]["content"]) for row in self.raw}
        eval_prompts = {normalize(row["input"]) for row in raw_eval}
        self.assertFalse(train_prompts & eval_prompts)
        self.assertFalse(
            {row["source_group_id"] for row in self.raw}
            & {row["source_group_id"] for row in raw_eval}
        )

    def test_group_aware_validation_split_is_disjoint_and_covers_all_tasks(self):
        train_indices, validation_indices = group_aware_split(
            self.train, sorted(TASKS), validation_fraction=0.2, seed=17,
            min_train_per_class=2, min_validation_per_class=1
        )
        train = [self.train[i] for i in train_indices]
        validation = [self.train[i] for i in validation_indices]
        self.assertEqual({row["task"] for row in train}, TASKS)
        self.assertEqual({row["task"] for row in validation}, TASKS)
        self.assertFalse(
            {row["source_group_id"] for row in train}
            & {row["source_group_id"] for row in validation}
        )

    def test_every_row_retains_explicit_ai_provenance(self):
        for row in self.raw:
            self.assertIs(row["synthetic"], True)
            self.assertEqual(row["review_status"], "ai_reviewed")
            self.assertEqual(row["source_type"], "ai_authored")
            self.assertEqual(row["review"]["reviewer_type"], "ai")
            if row["candidate_id"].startswith("ai-train-v3-"):
                self.assertEqual(row["provenance"], "neuro_core_n1_ai_authored_curation_v3")
            else:
                self.assertIn(row["provenance"], {
                    "neuro_core_n1_ai_authored_curation_v1",
                    "neuro_core_n1_ai_authored_curation_v2",
                })
        self.assertFalse(self.evaluation_human_reviewed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
