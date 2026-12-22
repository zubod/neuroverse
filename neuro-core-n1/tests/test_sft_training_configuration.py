import ast
import sys
import unittest
from pathlib import Path


TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train.py"
SCRIPTS_DIR = TRAIN_SCRIPT.parent
sys.path.insert(0, str(SCRIPTS_DIR))
from classifier_data import group_aware_split
from validate_data import TASKS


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

    def test_remote_training_and_evaluation_require_pinned_revision(self):
        evaluate_script = SCRIPTS_DIR / "evaluate.py"
        train_source = TRAIN_SCRIPT.read_text(encoding="utf-8")
        evaluate_source = evaluate_script.read_text(encoding="utf-8")
        generation_source = (SCRIPTS_DIR / "evaluate_generation.py").read_text(encoding="utf-8")
        for source in (train_source, evaluate_source, generation_source):
            self.assertIn("model_revision_required(args.model_id)", source)
            self.assertIn("--revision is required for remote --model-id", source)
            self.assertIn("validate_resolved_model_revision(model, revision" if source is generation_source else "validate_resolved_model_revision(model, args.revision)", source)
        self.assertIn("resolved_model_revision = validate_resolved_model_revision(model, args.revision)", train_source)
        self.assertLess(train_source.index("validate_resolved_model_revision(model, args.revision)"), train_source.index("Trainer("))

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


    def test_output_path_symlinks_are_rejected_before_model_loading_and_training(self):
        source = TRAIN_SCRIPT.read_text(encoding="utf-8")
        preflight = source.index('reject_symlink_components(output_root_input, "output directory")')
        self.assertLess(preflight, source.index("AutoTokenizer.from_pretrained"))
        self.assertLess(preflight, source.index("Trainer("))
        self.assertLess(preflight, source.index("trainer.train()"))
        self.assertIn("output directory exists but is not a directory", source)
        self.assertIn("output directory must be empty for a fresh reproducible SFT run", source)

    def test_metadata_captures_reproducible_runtime_and_training_configuration(self):
        source = TRAIN_SCRIPT.read_text(encoding="utf-8")
        required = (
            '"installed_distributions"',
            '"torch_git_version"',
            '"cuda_devices"',
            '"cudnn_version"',
            '"deterministic_algorithms_enabled"',
            '"training_arguments": training_args.to_dict()',
            '"trainer_state"',
            '"training_case_ids"',
            '"validation_case_ids"',
        )
        for marker in required:
            self.assertIn(marker, source)
        self.assertIn("importlib.metadata.distributions()", source)
        self.assertIn("torch.are_deterministic_algorithms_enabled()", source)
    def test_best_checkpoint_is_selected_by_validation_loss(self):
        call = self._call("TrainingArguments")
        keywords = {item.arg: item.value for item in call.keywords}
        self.assertEqual(ast.literal_eval(keywords["evaluation_strategy"]), "epoch")
        self.assertEqual(ast.literal_eval(keywords["save_strategy"]), "epoch")
        self.assertIs(ast.literal_eval(keywords["load_best_model_at_end"]), True)
        self.assertEqual(ast.literal_eval(keywords["metric_for_best_model"]), "eval_loss")
        self.assertIs(ast.literal_eval(keywords["greater_is_better"]), False)

    def test_best_checkpoint_is_verified_and_metadata_path_is_portable(self):
        source = TRAIN_SCRIPT.read_text(encoding="utf-8")
        self.assertLess(source.index("trainer.train()"), source.index("best_checkpoint_path ="))
        self.assertLess(source.index("best_checkpoint_path ="), source.index("trainer.save_model(args.output_dir)"))
        self.assertIn("best_checkpoint_path.relative_to(output_root)", source)
        self.assertIn('"model.safetensors", "pytorch_model.bin"', source)
        self.assertIn('"best_model_checkpoint": best_checkpoint_relative.as_posix()', source)
        self.assertIn('"best_model_checkpoint_exists": True', source)
        self.assertIn('"best_checkpoint_weights_sha256": best_checkpoint_weights_sha256', source)
        self.assertIn('"exported_weights_sha256": exported_weights_sha256', source)
        self.assertIn('"exported_package_files": exported_package_files', source)
        self.assertIn('best_checkpoint_weights_sha256', source)
        self.assertIn('exported model weights do not exactly match', source)

    def test_group_split_leaves_two_train_groups_and_one_validation_group_per_task(self):
        rows = []
        for task in sorted(TASKS):
            for group_index in range(3):
                for example_index in range(2):
                    rows.append({
                        "task": task,
                        "source_group_id": f"{task}-source-{group_index}",
                    })
        train_indices, validation_indices = group_aware_split(
            rows, sorted(TASKS), seed=17,
            min_train_per_class=2, min_validation_per_class=1,
        )
        train = [rows[index] for index in train_indices]
        validation = [rows[index] for index in validation_indices]
        self.assertFalse(
            {row["source_group_id"] for row in train}
            & {row["source_group_id"] for row in validation}
        )
        for task in TASKS:
            self.assertGreaterEqual(
                len({row["source_group_id"] for row in train if row["task"] == task}), 2
            )
            self.assertGreaterEqual(
                len({row["source_group_id"] for row in validation if row["task"] == task}), 1
            )

    def test_legacy_smoke_split_is_explicitly_separate(self):
        source = TRAIN_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("if args.allow_legacy_seed_smoke:", source)
        self.assertIn('"deterministic_row_split_legacy_smoke_only"', source)
        self.assertIn('"source_group_held_out"', source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
