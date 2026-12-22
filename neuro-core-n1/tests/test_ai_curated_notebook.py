import json
import unittest
from pathlib import Path


class AICuratedNotebookTests(unittest.TestCase):
    def test_colab_notebook_is_valid_and_code_cells_compile(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(notebook.get("nbformat"), 4)
        code_cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 6)
        for index, cell in enumerate(code_cells):
            compile("".join(cell.get("source", [])), f"{path}:cell-{index}", "exec")

    def test_notebook_preflights_exact_pinned_model_and_tokenizer(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        for required in (
            "MODEL_REVISION = '6cd0780140510ed618e05256fe178196d50e0ee9'",
            "EXPECTED_TOKENIZER_SHA256",
            "tokenizer.chat_template",
            "vocab.get('<|end|>') == 32003",
            "model.config.vocab_size == 32007",
            "model.config.max_position_embeddings == 1024",
            "model.config.tie_word_embeddings is True",
            "input_embeddings.data_ptr() == output_embeddings.data_ptr()",
            "Pinned model/tokenizer preflight: PASS",
        ):
            self.assertIn(required, source)

    def test_notebook_uses_isolated_feature_branch_and_explicit_ai_opt_in(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("feature/core-evolution", source)
        self.assertIn("--allow-ai-reviewed", source)
        self.assertIn("train_ai_reviewed_v3.jsonl", source)
        self.assertIn("generation_eval_ai_reviewed_v1.jsonl", source)
        self.assertIn("evaluate_generation.py", source)
        self.assertIn("baseline_generation_eval.json", source)
        self.assertIn("post_sft_generation_eval.json", source)
        self.assertIn("compare_generation_runs.py", source)
        self.assertIn("generation_comparison.json", source)
        self.assertIn("gen_comparison.get('evaluation_dataset_sha256') == RUN_CONTEXT['generation_eval_dataset_sha256']", source)
        self.assertIn("gen_comparison.get('quality_claim_eligible') is False", source)
        self.assertIn("generation_eval_dataset_sha256", source)
        self.assertIn("gen_baseline_result.get('evaluation_dataset_sha256') == RUN_CONTEXT['generation_eval_dataset_sha256']", source)
        self.assertIn("gen_baseline_result.get('training_dataset_sha256') == RUN_CONTEXT['train_dataset_sha256']", source)
        self.assertIn("gen_post.get('evaluation_dataset_sha256') == RUN_CONTEXT['generation_eval_dataset_sha256']", source)
        self.assertIn("gen_post.get('training_dataset_sha256') == RUN_CONTEXT['train_dataset_sha256']", source)
        self.assertIn("len(train_rows) == 128", source)
        self.assertIn("training_reviewed') is False", source)
        self.assertIn("quality_claim_eligible') is False", source)
        self.assertNotIn("git', '-C', str(REPO), 'reset', '--hard", source)



    def test_notebook_uses_unique_immutable_run_artifacts_and_verified_drive_backup(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("RUN_ROOT = Path('artifacts/ai_curated_runs') / RUN_ID", source)
        self.assertIn("shutil.copytree(ROOT / 'scripts', RUN_ROOT / 'source' / 'scripts', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))", source)
        self.assertIn("shutil.copytree(ROOT / 'schemas', RUN_ROOT / 'source' / 'schemas')", source)
        self.assertIn("manifest_v3.json", source)
        self.assertIn("2026-12-22-ai-curated-corpus-review.md", source)
        self.assertIn("metadata.get('resolved_model_revision') == MODEL_REVISION", source)
        self.assertIn("post.get('evaluation_dataset_sha256') == RUN_CONTEXT['eval_dataset_sha256']", source)
        self.assertIn("exist_ok=False", source)
        self.assertIn("run_manifest.json", source)
        self.assertIn("scripts/verify_run_bundle.py", source)
        self.assertIn("backup_audit_result.get('verified') is True", source)
        self.assertIn("source_manifest_hash == backup_manifest_hash", source)
        self.assertIn("sha256_file(destination", source)
        self.assertIn("Refusing to overwrite an existing checkpoint-stage backup or manifest", source)
        self.assertIn("Existing Drive artifact differs from source", source)
        self.assertIn("stage_manifest_path", source)
        self.assertIn("inventory_tree(destination) == source_inventory", source)
        self.assertIn("destination_inventory.get(relative)", source)
        self.assertIn("relative in destination_inventory", source)
        self.assertNotIn("except Exception as exc", source)
        self.assertNotIn("artifacts/ai_curated_v2/baseline_eval.json", source)
        self.assertNotIn("artifacts/ai_curated_v2/mossez_sft", source)



    def test_run_bundle_is_bound_to_clean_feature_branch_commit_and_tree(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("GIT_BRANCH == EXPECTED_SOURCE_BRANCH", source)
        self.assertIn("GIT_COMMIT == GIT_REMOTE_HEAD", source)
        self.assertIn("GIT_WORKTREE_STATUS", source)
        self.assertIn("GIT_COMMIT_AFTER_TESTS == GIT_COMMIT", source)
        self.assertIn("GIT_TREE_AFTER_TESTS == GIT_TREE_SHA", source)
        self.assertIn("GIT_COMMIT_BEFORE_MANIFEST == RUN_CONTEXT['git_commit']", source)
        self.assertIn("GIT_TREE_BEFORE_MANIFEST == RUN_CONTEXT['git_tree_sha']", source)
        self.assertIn("GIT_WORKTREE_STATUS_FINAL", source)
        self.assertIn("'git_tree_sha': GIT_TREE_SHA", source)
        self.assertIn("'git_remote_url': GIT_REMOTE_URL", source)
        self.assertIn("'git_worktree_clean': not bool(GIT_WORKTREE_STATUS)", source)
        self.assertIn("'generation_evaluation_rows': len(gen_eval_rows)", source)
        self.assertIn("'--expected-git-commit', RUN_CONTEXT['git_commit']", source)
        self.assertIn("Run bundle manifest + source provenance: VERIFIED", source)

    def test_notebook_validates_baseline_provenance_before_sft(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = [
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        ]
        baseline = next(cell for cell in code if "BASELINE = RUN_ROOT" in cell)
        sft = next(cell for cell in code if "CHECKPOINT = RUN_ROOT" in cell)
        required = (
            "baseline_result.get('resolved_model_revision') == MODEL_REVISION",
            "baseline_result.get('evaluation_dataset_sha256') == RUN_CONTEXT['eval_dataset_sha256']",
            "baseline_result.get('cases') == 200",
            "baseline_result.get('evaluation_ai_reviewed') is True",
            "baseline_result.get('evaluation_reviewed') is False",
            "baseline_result.get('quality_claim_eligible') is False",
            "baseline_result.get('model_context_limit') == compatibility['context_limit']",
            "baseline_result.get('generation_stop_token_ids') == compatibility['generation_stop_token_ids']",
        )
        for item in required:
            self.assertIn(item, baseline)
        self.assertLess(code.index(baseline), code.index(sft))

    def test_notebook_pins_remote_baseline_but_allows_local_post_sft_checkpoint(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        code = [
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        ]
        baseline = next(cell for cell in code if "gen_cmd = [" in cell)
        post = next(cell for cell in code if "gen_post_cmd = [" in cell)
        self.assertIn("'--model-id', MODEL_ID, '--revision', MODEL_REVISION", baseline)
        self.assertIn("'--model-id', str(CHECKPOINT)", post)
        self.assertNotIn("'--revision'", post)
        self.assertIn("model_revision_required(args.model_id)", (
            Path(__file__).resolve().parents[1] / "scripts" / "evaluate_generation.py"
        ).read_text(encoding="utf-8"))

    def test_notebook_accounts_for_group_heldout_train_validation_split(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("metadata.get('total_reviewed_examples') == 128", source)
        self.assertIn("metadata.get('training_examples', 0) + metadata.get('validation_examples', 0) == 128", source)
        self.assertNotIn("metadata.get('training_examples') == 96", source)
        self.assertIn("metadata.get('best_model_checkpoint')", source)
        self.assertIn("metadata.get('best_model_checkpoint_exists') is True", source)
        self.assertIn("Path(metadata['best_model_checkpoint']).is_absolute() is False", source)
        self.assertIn("best_model_checkpoint_policy", source)
        self.assertIn("required_checkpoint_files", source)
        self.assertIn("tokenizer.json", source)
        self.assertIn("checkpoint_package_size.json", source)
        self.assertIn("total_mib", source)
        self.assertIn("scripts/audit_bundle.py", source)
        self.assertIn("checkpoint-stage Drive backup", source)
        self.assertIn("checkpoint_stage_manifest.json", source)
        self.assertIn("item.is_symlink()", source)
        self.assertIn("stage_manifest.get('file_count') == len(stage_files)", source)
        self.assertIn("stage_manifest.get('stage') == 'checkpoint_saved_and_offline_reload_verified'", source)
        self.assertIn("inventory_tree(destination)", source)
        self.assertIn("Existing Drive artifact differs from source", source)
        self.assertIn("gpt_blind_review_cases", source)
        self.assertIn("saved_tokenizer_sha256", source)
        self.assertIn("compatibility['tokenizer_sha256']", source)
        self.assertIn("checkpoint_package_audit.json", source)
        self.assertIn("verify_checkpoint_reload.py", source)
        self.assertIn("checkpoint_reload_audit.json", source)
        self.assertIn("reload_audit.get('reload_verified') is True", source)
        self.assertIn("reload_audit.get('tokenizer_sha256') == metadata.get('saved_tokenizer_sha256')", source)
        self.assertIn("package_audit.get('required_files_present') is True", source)
        self.assertIn("package_audit.get('recognized_weights_present') is True", source)
        self.assertIn("not final mobile package", source)
        self.assertIn("post.get('model_id') == str(CHECKPOINT)", source)
        self.assertIn("post.get('model_tokenizer_compatibility', {}).get('output_vocabulary') == 32007", source)




    def test_run_archive_includes_tests_and_project_readme(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("shutil.copytree(ROOT / 'tests', RUN_ROOT / 'source' / 'tests'", source)
        self.assertIn("ignore=shutil.ignore_patterns('__pycache__', '*.pyc')", source)
        self.assertIn("shutil.copy2(ROOT / 'README.md', RUN_ROOT / 'source' / 'README.md')", source)
        self.assertIn("train_rows + eval_rows + gen_eval_rows", source)
        self.assertIn("manifest_files", source)
        self.assertIn("2026-12-22-run-bundle-provenance-audit-v1.md", source)
        self.assertIn("2026-12-22-gpt-expert-review-protocol-v1.md", source)
        self.assertIn("2026-12-22-gpt-expert-review-numeric-target-audit-v1.md", source)
        self.assertIn("2026-12-22-gpt-expert-review-semantic-consistency-v1.md", source)
        self.assertIn("2026-12-22-gpt-expert-review-classification-holdout-v1.md", source)
        self.assertIn("prepare_gpt_review_bundle.py", source)
        self.assertIn("gpt_blind_review_packet.jsonl", source)
        self.assertIn("gpt_review_unblind_map.json", source)
        self.assertIn("packet_cases", source)

    def test_notebook_requires_complete_checkpoint_package_hash_audit(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("'exported_package_files'", source)
        self.assertIn("exported_package_file_count", source)
        self.assertIn("exported_package_files_sha256", source)
        self.assertIn("scripts/verify_checkpoint_reload.py", source)

    def test_notebook_requires_identical_baseline_and_post_sft_generation_config(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("gen_baseline_result.get('generation_config')", source)
        self.assertIn("gen_post.get('generation_config') == gen_decode_config", source)
        self.assertIn("gen_comparison.get('generation_config') == gen_decode_config", source)
        self.assertIn("tokenizer_vocab_sha256", source)
        self.assertIn("tokenizer_backend_sha256", source)
        self.assertIn("chat_template_sha256", source)
        self.assertIn("special_tokens_map_sha256", source)
        self.assertIn("'max_new_tokens') == 180", source)

    def test_notebook_checkpoint_preflight_requires_root_level_package_files(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\n".join("".join(cell.get("source", [])) for cell in notebook["cells"])
        self.assertIn("CHECKPOINT.iterdir()", source)
        self.assertIn("weight_files = [p for p in CHECKPOINT.iterdir()", source)
        self.assertIn("checkpoint_files = sorted(p for p in CHECKPOINT.rglob('*')", source)
        self.assertIn("scripts/audit_bundle.py", source)

if __name__ == "__main__":
    unittest.main(verbosity=2)
