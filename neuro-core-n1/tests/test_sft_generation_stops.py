import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from sft_encoding import generation_stop_token_ids


class StopTokenizer:
    eos_token_id = 2

    def get_vocab(self):
        return {"<|end|>": 3}


class SFTGenerationStopTests(unittest.TestCase):
    def test_helper_returns_assistant_end_and_eos(self):
        self.assertEqual(generation_stop_token_ids(StopTokenizer()), [3, 2])

    def test_evaluator_passes_all_stop_ids_to_generate(self):
        source = (SCRIPTS / "evaluate.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        generate_calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "generate"
        ]
        self.assertEqual(len(generate_calls), 1)
        keywords = {item.arg: item.value for item in generate_calls[0].keywords}
        self.assertEqual(ast.unparse(keywords["eos_token_id"]), "stop_token_ids")

    def test_evaluation_report_records_stop_ids(self):
        source = (SCRIPTS / "evaluate.py").read_text(encoding="utf-8")
        self.assertIn('"generation_stop_token_ids": stop_token_ids', source)

    def test_training_metadata_records_stop_ids(self):
        source = (SCRIPTS / "train.py").read_text(encoding="utf-8")
        self.assertIn('"generation_stop_token_ids": stop_token_ids', source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
