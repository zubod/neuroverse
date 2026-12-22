import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compare_generation_runs import compare_runs


def run(**overrides):
    value = {
        "cases": 24,
        "schema_valid_rate": 0.5,
        "field_accuracy": {"task": 0.25, "risk": 0.75},
        "confidence_mae": 0.2,
        "evaluation_dataset_sha256": "a" * 64,
        "training_dataset_sha256": "b" * 64,
        "evaluation_ai_reviewed": True,
        "evaluation_reviewed": False,
        "quality_claim_eligible": False,
        "model_id": "model",
        "generation_config": {
            "config_version": "generation.decode.v1",
            "max_input_length": 1024,
            "max_new_tokens": 180,
            "model_context_limit": 1024,
            "do_sample": False,
            "num_beams": 1,
            "repetition_penalty": 1.0,
            "length_penalty": 1.0,
            "pad_token_id": 0,
            "eos_token_ids": [2],
            "tokenizer_vocab_size": 32007,
            "tokenizer_vocab_sha256": "c" * 64,
            "tokenizer_backend_sha256": "d" * 64,
            "chat_template_sha256": "e" * 64,
            "special_tokens_map_sha256": "f" * 64,
        },
    }
    value.update(overrides)
    return value


class CompareGenerationRunsTests(unittest.TestCase):
    def test_computes_deltas_for_same_frozen_holdout(self):
        result = compare_runs(run(), run(
            schema_valid_rate=0.75,
            field_accuracy={"task": 0.5, "risk": 0.5},
            confidence_mae=0.1,
            model_id="checkpoint",
        ))
        self.assertEqual(result["schema_valid_rate"]["delta"], 0.25)
        self.assertEqual(result["field_accuracy"]["task"]["delta"], 0.25)
        self.assertEqual(result["field_accuracy"]["risk"]["delta"], -0.25)
        self.assertAlmostEqual(result["confidence_mae"]["delta"], -0.1)
        self.assertFalse(result["quality_claim_eligible"])

    def test_rejects_different_evaluation_dataset(self):
        with self.assertRaisesRegex(ValueError, "evaluation dataset SHA-256 mismatch"):
            compare_runs(run(), run(evaluation_dataset_sha256="c" * 64))

    def test_rejects_different_training_dataset(self):
        with self.assertRaisesRegex(ValueError, "training dataset SHA-256 mismatch"):
            compare_runs(run(), run(training_dataset_sha256="c" * 64))

    def test_rejects_mismatched_case_count_or_fields(self):
        with self.assertRaisesRegex(ValueError, "case count mismatch"):
            compare_runs(run(), run(cases=23))
        with self.assertRaisesRegex(ValueError, "field accuracy keys mismatch"):
            compare_runs(run(), run(field_accuracy={"task": 0.5}))

    def test_rejects_mismatched_generation_config(self):
        changed = dict(run()["generation_config"])
        changed["max_new_tokens"] = 160
        with self.assertRaisesRegex(ValueError, "generation config mismatch"):
            compare_runs(run(), run(generation_config=changed))

    def test_rejects_missing_or_invalid_generation_config(self):
        with self.assertRaisesRegex(ValueError, "generation_config fields"):
            compare_runs(run(), run(generation_config=None))
        changed = dict(run()["generation_config"])
        changed["tokenizer_backend_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "tokenizer_backend_sha256 SHA-256"):
            compare_runs(run(), run(generation_config=changed))

    def test_rejects_quality_or_provenance_claim_drift(self):
        with self.assertRaisesRegex(ValueError, "quality_claim_eligible"):
            compare_runs(run(), run(quality_claim_eligible=True))
        with self.assertRaisesRegex(ValueError, "provenance"):
            compare_runs(run(), run(evaluation_reviewed=True))

    def test_rejects_invalid_metrics(self):
        with self.assertRaisesRegex(ValueError, "schema_valid_rate"):
            compare_runs(run(), run(schema_valid_rate=float("nan")))
        with self.assertRaisesRegex(ValueError, "field accuracy"):
            compare_runs(run(), run(field_accuracy={"task": 1.2}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
