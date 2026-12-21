import ast
import unittest
from pathlib import Path


TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train.py"


class SFTTrainingConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse(TRAIN_SCRIPT.read_text(encoding="utf-8"))

    def _call(self, name):
        return next(
            node for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == name
        )

    def test_normal_sft_uses_group_aware_split(self):
        calls = [
            node for node in ast.walk(self.tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "group_aware_split"
        ]
        self.assertEqual(len(calls), 1)
        keywords = {item.arg: item.value for item in calls[0].keywords}
        self.assertEqual(ast.literal_eval(keywords["min_train_per_class"]), 2)
        self.assertEqual(ast.literal_eval(keywords["min_validation_per_class"]), 1)

    def test_trainer_receives_held_out_eval_dataset(self):
        call = self._call("Trainer")
        keywords = {item.arg for item in call.keywords}
        self.assertIn("train_dataset", keywords)
        self.assertIn("eval_dataset", keywords)

    def test_best_checkpoint_is_selected_by_validation_loss(self):
        call = self._call("TrainingArguments")
        keywords = {item.arg: item.value for item in call.keywords}
        self.assertEqual(ast.literal_eval(keywords["evaluation_strategy"]), "epoch")
        self.assertEqual(ast.literal_eval(keywords["save_strategy"]), "epoch")
        self.assertIs(ast.literal_eval(keywords["load_best_model_at_end"]), True)
        self.assertEqual(ast.literal_eval(keywords["metric_for_best_model"]), "eval_loss")
        self.assertIs(ast.literal_eval(keywords["greater_is_better"]), False)

    def test_legacy_smoke_split_is_explicitly_separate(self):
        source = TRAIN_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("if args.allow_legacy_seed_smoke:", source)
        self.assertIn('"deterministic_row_split_legacy_smoke_only"', source)
        self.assertIn('"source_group_held_out"', source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
