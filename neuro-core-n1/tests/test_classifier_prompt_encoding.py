import ast
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_task_classifier.py"


class ClassifierPromptEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = ast.parse(SCRIPT.read_text(encoding="utf-8"))

    def _function(self, name):
        return next(
            node for node in self.module.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == name
        )

    def test_chat_template_is_rendered_as_text_before_tokenization(self):
        function = self._function("format_prompt")
        calls = [
            node for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "apply_chat_template"
        ]
        self.assertEqual(len(calls), 1)
        keywords = {item.arg: item.value for item in calls[0].keywords}
        self.assertIsInstance(keywords.get("tokenize"), ast.Constant)
        self.assertIs(keywords["tokenize"].value, False)
        self.assertIsInstance(keywords.get("add_generation_prompt"), ast.Constant)
        self.assertIs(keywords["add_generation_prompt"].value, True)

    def test_rendered_template_is_not_given_duplicate_special_tokens(self):
        function = self._function("encode_features")
        calls = [
            node for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "tokenizer"
        ]
        self.assertEqual(len(calls), 1)
        keywords = {item.arg: item.value for item in calls[0].keywords}
        self.assertIn("add_special_tokens", keywords)
        self.assertIsInstance(keywords["add_special_tokens"], ast.Constant)
        self.assertIs(keywords["add_special_tokens"].value, False)
        self.assertIs(keywords["truncation"].value, False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
