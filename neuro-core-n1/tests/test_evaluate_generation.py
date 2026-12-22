import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_generation import load_generation_eval, score_predictions, model_revision_required, validate_generation_model_tokenizer, validate_generation_context, attach_run_metadata, build_generation_config

DATA = ROOT / "data" / "ai_curated" / "generation_eval_ai_reviewed_v1.jsonl"
TRAIN = ROOT / "data" / "ai_curated" / "train_ai_reviewed_v3.jsonl"


class GenerationEvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_generation_eval(DATA, TRAIN)

    def test_run_metadata_pins_dataset_hashes_and_ai_provenance(self):
        summary = score_predictions(self.rows, [
            {"case_id": row["case_id"], "raw": json.dumps(row["target"])}
            for row in self.rows
        ])
        result = attach_run_metadata(
            summary, DATA, TRAIN,
            model_id="mossez-systems/Mossez-100M-Instruct",
            revision="6cd0780140510ed618e05256fe178196d50e0ee9",
            prediction_source="model_generation",
        )
        import hashlib
        self.assertEqual(result["evaluation_dataset_sha256"], hashlib.sha256(DATA.read_bytes()).hexdigest())
        self.assertEqual(result["training_dataset_sha256"], hashlib.sha256(TRAIN.read_bytes()).hexdigest())
        self.assertEqual(result["model_id"], "mossez-systems/Mossez-100M-Instruct")
        self.assertEqual(result["requested_model_revision"], "6cd0780140510ed618e05256fe178196d50e0ee9")
        self.assertTrue(result["evaluation_ai_reviewed"])
        self.assertFalse(result["evaluation_reviewed"])
        self.assertEqual(result["prediction_source"], "model_generation")
        self.assertFalse(result["quality_claim_eligible"])


    def test_generation_config_pins_decoding_context_and_tokenizer(self):
        class Backend:
            def to_str(self):
                return '{"model":"wordlevel","vocab":{"a":0,"b":1,"c":2}}'
        class Tokenizer:
            pad_token_id = 0
            backend_tokenizer = Backend()
            chat_template = "{{ messages }}"
            special_tokens_map = {"pad_token": "<pad>", "eos_token": "<eos>"}
            def get_vocab(self):
                return {"a": 0, "b": 1, "c": 2}
        class Model:
            config = type("Config", (), {"max_position_embeddings": 1024})()
        config = build_generation_config(Tokenizer(), Model(), 1024, 180, [2, 3])
        self.assertEqual(config["config_version"], "generation.decode.v1")
        self.assertFalse(config["do_sample"])
        self.assertEqual(config["num_beams"], 1)
        self.assertEqual(config["max_input_length"], 1024)
        self.assertEqual(config["max_new_tokens"], 180)
        self.assertEqual(config["model_context_limit"], 1024)
        self.assertEqual(config["eos_token_ids"], [2, 3])
        self.assertEqual(len(config["tokenizer_vocab_sha256"]), 64)
        self.assertEqual(len(config["tokenizer_backend_sha256"]), 64)
        self.assertEqual(len(config["chat_template_sha256"]), 64)
        self.assertEqual(len(config["special_tokens_map_sha256"]), 64)

    def test_remote_model_requires_revision_but_local_checkpoint_does_not(self):
        with tempfile.TemporaryDirectory() as temp:
            self.assertFalse(model_revision_required(temp))
        self.assertTrue(model_revision_required("mossez-systems/Mossez-100M-Instruct"))

    def test_generation_path_uses_shared_tokenizer_model_compatibility_gate(self):
        class Embedding:
            def __init__(self, count):
                self.num_embeddings = count
        class Model:
            config = type("Config", (), {})()
            def get_input_embeddings(self):
                return Embedding(32007)
            def get_output_embeddings(self):
                return Embedding(32007)
        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 2
            def get_vocab(self):
                return {"<pad>": 0, "<|end|>": 32003, "<eos>": 2}
        result = validate_generation_model_tokenizer(Tokenizer(), Model())
        self.assertEqual(result, {"input_embeddings": 32007, "output_vocabulary": 32007})

    def test_generation_compatibility_gate_rejects_input_or_output_vocab_mismatch(self):
        class Embedding:
            def __init__(self, count):
                self.num_embeddings = count
        class Model:
            config = type("Config", (), {})()
            def __init__(self, input_count, output_count):
                self.input_count = input_count
                self.output_count = output_count
            def get_input_embeddings(self):
                return Embedding(self.input_count)
            def get_output_embeddings(self):
                return Embedding(self.output_count)
        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 2
            def get_vocab(self):
                return {"<pad>": 0, "<|end|>": 32003, "<eos>": 2}

        with self.assertRaisesRegex(ValueError, "input embedding range"):
            validate_generation_model_tokenizer(Tokenizer(), Model(32003, 32007))
        with self.assertRaisesRegex(ValueError, "output vocabulary range"):
            validate_generation_model_tokenizer(Tokenizer(), Model(32007, 32003))

    def test_generation_context_gate_rejects_unknown_and_exceeded_context(self):
        class TensorShape:
            shape = (1, 900)
        class BatchEncoding:
            def get(self, key):
                return TensorShape() if key == "input_ids" else None
        class Model:
            config = type("Config", (), {"max_position_embeddings": 1024})()

        self.assertEqual(validate_generation_context(Model(), [BatchEncoding()], 100), 1024)
        with self.assertRaisesRegex(ValueError, "exceeds verified model context"):
            validate_generation_context(Model(), [BatchEncoding()], 125)
        class UnknownContextModel:
            config = type("Config", (), {})()
        with self.assertRaisesRegex(ValueError, "context limit is unavailable"):
            validate_generation_context(UnknownContextModel(), [BatchEncoding()], 10)

    def test_holdout_has_24_balanced_cases_and_is_separate_from_training(self):
        self.assertEqual(len(self.rows), 24)
        counts = {}
        for row in self.rows:
            task = row["target"]["task"]
            counts[task] = counts.get(task, 0) + 1
        self.assertEqual(set(counts.values()), {3})
        self.assertEqual(len(counts), 8)

    def test_loader_preserves_original_prompt_text_for_generation(self):
        row = self.rows[0]
        raw_rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
        expected = raw_rows[0]["messages"][1]["content"]
        self.assertEqual(row["prompt"], expected)
        self.assertNotEqual(row["prompt"], row["prompt"].casefold())


    def test_scored_report_exports_blind_packet_without_reference_targets(self):
        predictions = [
            {"case_id": row["case_id"], "raw": json.dumps(row["target"], ensure_ascii=False)}
            for row in self.rows
        ]
        result = score_predictions(self.rows, predictions)
        packet = result["blind_review_packet"]
        self.assertEqual(len(packet), 24)
        self.assertEqual(set(packet[0]), {"case_id", "prompt", "raw_output"})
        self.assertNotIn("target", packet[0])
        self.assertNotIn("task", packet[0])


    def test_missing_post_cycle_measurements_require_manual_review(self):
        row = next(item for item in self.rows if item["case_id"] == "gen-eval-v1-023")
        self.assertEqual(row["target"]["verification"]["method"], "manual_review")
        self.assertIn("фактические метрики", row["prompt"])

    def test_forecast_metric_is_explicit_in_ambiguous_prompt(self):
        row = next(item for item in self.rows if item["case_id"] == "gen-eval-v1-015")
        self.assertIn("activity_mean", row["prompt"])
        self.assertEqual(row["target"]["expected"]["metric"], "activity_mean")

    def test_perfect_structured_predictions_score_one(self):
        predictions = [
            {"case_id": row["case_id"], "raw": json.dumps(row["target"], ensure_ascii=False)}
            for row in self.rows
        ]
        result = score_predictions(self.rows, predictions)
        self.assertEqual(result["schema_valid_rate"], 1.0)
        self.assertTrue(all(value == 1.0 for value in result["field_accuracy"].values()))
        self.assertEqual(result["confidence_mae"], 0.0)
        self.assertFalse(result["quality_claim_eligible"])

    def test_expected_target_is_scored_with_numeric_tolerance(self):
        predictions = [
            {"case_id": row["case_id"], "raw": json.dumps(row["target"])}
            for row in self.rows
        ]
        target = json.loads(predictions[0]["raw"])
        if target["expected"]["target"] is None:
            target["expected"]["target"] = 0.01
        else:
            target["expected"]["target"] += 0.01
        predictions[0]["raw"] = json.dumps(target)
        result = score_predictions(self.rows, predictions)
        self.assertLess(result["field_accuracy"]["expected.target"], 1.0)

    def test_invalid_json_is_counted_as_invalid_not_credited(self):
        predictions = [
            {"case_id": row["case_id"], "raw": "not json" if i == 0 else json.dumps(row["target"])}
            for i, row in enumerate(self.rows)
        ]
        result = score_predictions(self.rows, predictions)
        self.assertEqual(result["schema_valid_count"], 23)
        self.assertEqual(result["schema_valid_rate"], 23 / 24)
        self.assertEqual(result["field_accuracy"]["task"], 23 / 24)

    def test_duplicate_prediction_ids_are_rejected(self):
        row = self.rows[0]
        with self.assertRaisesRegex(ValueError, "duplicate prediction"):
            score_predictions(self.rows, [
                {"case_id": row["case_id"], "raw": json.dumps(row["target"])},
                {"case_id": row["case_id"], "raw": json.dumps(row["target"])},
            ])

    def test_missing_or_extra_prediction_ids_are_rejected(self):
        predictions = [
            {"case_id": row["case_id"], "raw": json.dumps(row["target"])}
            for row in self.rows[:-1]
        ]
        with self.assertRaisesRegex(ValueError, "ID set mismatch"):
            score_predictions(self.rows, predictions)

    def test_duplicate_dataset_case_is_rejected(self):
        lines = DATA.read_text(encoding="utf-8").splitlines()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "duplicate.jsonl"
            path.write_text("\n".join(lines + [lines[0]]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate case_id"):
                load_generation_eval(path, TRAIN)

    def test_ai_review_record_requires_timestamp_and_rationale(self):
        rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
        rows[0]["review"]["reviewed_at"] = "2026-12-22T13:00:00"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "missing-timezone.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must include a timezone"):
                load_generation_eval(path, TRAIN)

        rows[0]["review"]["reviewed_at"] = "2026-12-22T13:00:00Z"
        rows[0]["review"]["rationale"] = "short"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "weak-rationale.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "substantive AI review rationale"):
                load_generation_eval(path, TRAIN)

    def test_ai_provenance_cannot_be_mislabeled_as_human(self):
        rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
        rows[0]["review"]["reviewer_type"] = "human"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad-provenance.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "AI review record"):
                load_generation_eval(path, TRAIN)


if __name__ == "__main__":
    unittest.main(verbosity=2)
