import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_massive_ru_aux import make_aux_record, prepare, quality_decision


def good_row(row_id="1", partition="train"):
    return {
        "id": row_id,
        "locale": "ru-RU",
        "partition": partition,
        "scenario": "alarm",
        "intent": "alarm_set",
        "utt": "Разбуди меня завтра в семь утра",
        "annot_utt": "Разбуди меня [date : завтра] в [time : семь утра]",
        "worker_id": "translator-1",
        "judgments": [
            {"worker_id": "judge-1", "intent_score": 1, "slots_score": 1, "grammar_score": 4,
             "spelling_score": 2, "language_identification": "target"},
            {"worker_id": "judge-2", "intent_score": 1, "slots_score": 1, "grammar_score": 3,
             "spelling_score": 2, "language_identification": "target"},
            {"worker_id": "judge-3", "intent_score": 1, "slots_score": 1, "grammar_score": 4,
             "spelling_score": 2, "language_identification": "target"},
        ],
    }


class MassiveRuAuxTests(unittest.TestCase):
    def test_strict_high_quality_row_is_accepted(self):
        ok, reason, reviewers = quality_decision(good_row())
        self.assertTrue(ok)
        self.assertEqual(reason, "accepted")
        self.assertEqual(reviewers, 3)

    def test_official_amazon_jsonl_judgment_list_schema_is_accepted(self):
        # Mirrors the official Alexa/MASSIVE raw JSONL structure.
        row = {
            "id": "ru-raw-001", "locale": "ru-RU", "partition": "train",
            "scenario": "alarm", "intent": "alarm_set",
            "utt": "Разбуди меня завтра в семь утра",
            "annot_utt": "Разбуди меня [date : завтра] в [time : семь утра]",
            "worker_id": "translator-worker",
            "slot_method": [{"slot": "time", "method": "translation"}],
            "judgments": [
                {"worker_id": "judge-32", "intent_score": 1, "slots_score": 1, "grammar_score": 4, "spelling_score": 2, "language_identification": "target"},
                {"worker_id": "judge-8", "intent_score": 1, "slots_score": 1, "grammar_score": 4, "spelling_score": 2, "language_identification": "target"},
                {"worker_id": "judge-28", "intent_score": 1, "slots_score": 1, "grammar_score": 4, "spelling_score": 2, "language_identification": "target"}
            ]
        }
        ok, reason, reviewers = quality_decision(row)
        self.assertTrue(ok, reason)
        self.assertEqual(reviewers, 3)
        record = make_aux_record(row, reviewers)
        self.assertEqual(record["source_row_id"], "ru-raw-001")
        self.assertEqual(record["source_dataset"], "Amazon MASSIVE")
        self.assertEqual(record["source_revision"], "1.1")
        self.assertFalse(record["n1_eight_class_training_eligible"])

    def test_reasonable_but_not_exact_intent_is_excluded(self):
        row = good_row()
        row["judgments"][2]["intent_score"] = 2
        self.assertEqual(quality_decision(row)[1], "intent_not_unanimously_exact")

    def test_low_grammar_is_excluded(self):
        row = good_row()
        row["judgments"][1]["grammar_score"] = 2
        self.assertEqual(quality_decision(row)[1], "grammar_below_threshold")

    def test_spelling_error_is_excluded(self):
        row = good_row()
        row["judgments"][0]["spelling_score"] = 1
        self.assertEqual(quality_decision(row)[1], "spelling_below_threshold")

    def test_non_target_language_is_excluded(self):
        row = good_row()
        row["judgments"][0]["language_identification"] = "target & english"
        self.assertEqual(quality_decision(row)[1], "language_identification_not_target")

    def test_insufficient_distinct_judges_is_excluded(self):
        row = good_row()
        row["judgments"] = row["judgments"][:1]
        self.assertEqual(quality_decision(row)[1], "insufficient_distinct_judges")

    def test_non_russian_locale_is_excluded(self):
        row = good_row()
        row["locale"] = "en-US"
        self.assertEqual(quality_decision(row)[1], "wrong_locale")

    def test_output_does_not_retain_worker_ids_or_claim_n1_eligibility(self):
        row = good_row()
        record = make_aux_record(row, 3)
        encoded = json.dumps(record, ensure_ascii=False)
        self.assertNotIn("judge-1", encoded)
        self.assertNotIn("translator-1", encoded)
        self.assertTrue(record["human_judged"])
        self.assertIsNone(record["review_timestamp"])
        self.assertFalse(record["n1_eight_class_training_eligible"])

    def test_dev_partition_normalizes_to_validation(self):
        row = good_row(partition="dev")
        record = make_aux_record(row, 3)
        self.assertEqual(record["partition"], "validation")

    def test_parquet_is_rejected_to_preserve_raw_judgment_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "normalized.parquet"
            path.write_bytes(b"not-read")
            with self.assertRaisesRegex(ValueError, "original MASSIVE JSONL"):
                prepare([path])

    def test_duplicate_source_ids_across_splits_fail_closed(self):
        first = good_row(partition="train")
        second = good_row(partition="test")
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "train.jsonl"
            p2 = Path(tmp) / "test.jsonl"
            p1.write_text(json.dumps(first) + "\n", encoding="utf-8")
            p2.write_text(json.dumps(second) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "appears in multiple splits"):
                prepare([p1, p2])


if __name__ == "__main__":
    unittest.main(verbosity=2)
