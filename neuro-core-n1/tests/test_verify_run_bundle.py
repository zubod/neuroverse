import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from verify_run_bundle import verify_run_bundle


class RunBundleVerificationTests(unittest.TestCase):
    def make_bundle(self, root):
        (root / "source" / "scripts").mkdir(parents=True)
        (root / "source" / "scripts" / "train.py").write_text("print('train')\n", encoding="utf-8")
        (root / "datasets").mkdir()
        (root / "datasets" / "train_ai_reviewed_v3.jsonl").write_text("train-data", encoding="utf-8")
        (root / "datasets" / "eval_ai_reviewed_v1.jsonl").write_text("eval-data", encoding="utf-8")
        (root / "datasets" / "generation_eval_ai_reviewed_v1.jsonl").write_text("generation-data", encoding="utf-8")
        (root / "run_context.json").write_text(json.dumps({
            "run_id": "test-run",
            "repository": "zubod/neuroverse",
            "branch": "feature/core-evolution",
            "git_commit": "a" * 64,
            "git_tree_sha": "b" * 64,
            "git_remote_url": "https://github.com/zubod/neuroverse.git",
            "git_worktree_clean": True,
            "model_id": "mossez-systems/Mossez-100M-Instruct",
            "model_revision": "6cd0780140510ed618e05256fe178196d50e0ee9",
            "train_dataset_sha256": hashlib.sha256((root / "datasets" / "train_ai_reviewed_v3.jsonl").read_bytes()).hexdigest(),
            "eval_dataset_sha256": hashlib.sha256((root / "datasets" / "eval_ai_reviewed_v1.jsonl").read_bytes()).hexdigest(),
            "generation_eval_dataset_sha256": hashlib.sha256((root / "datasets" / "generation_eval_ai_reviewed_v1.jsonl").read_bytes()).hexdigest(),
            "training_rows": 128,
            "evaluation_rows": 200,
            "generation_evaluation_rows": 24,
            "provenance": "AI-authored / AI-reviewed; research-only",
        }), encoding="utf-8")
        files = []
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            files.append({
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        context = json.loads((root / "run_context.json").read_text(encoding="utf-8"))
        eval_hash = context["eval_dataset_sha256"]
        generation_hash = context["generation_eval_dataset_sha256"]
        train_hash = context["train_dataset_sha256"]
        generation_config = {"config_version": "generation.decode.v1", "max_new_tokens": 180}
        def report(path, value):
            destination = root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(value), encoding="utf-8")
        classification_common = {
            "cases": 200, "evaluation_dataset_sha256": eval_hash,
            "evaluation_ai_reviewed": True, "evaluation_reviewed": False,
            "quality_claim_eligible": False,
            "blind_review_packet": [{"case_id": f"classification-{i:04d}", "prompt": "prompt", "raw_output": "{}"} for i in range(1, 201)],
        }
        report("baseline_eval.json", {
            **classification_common, "model_id": context["model_id"],
            "requested_model_revision": context["model_revision"],
            "resolved_model_revision": context["model_revision"],
        })
        report("post_sft_eval.json", {
            **classification_common, "model_id": "artifacts/ai_curated_runs/test-run/mossez_sft",
            "blind_review_packet": [{"case_id": f"classification-{i:04d}", "prompt": "prompt", "raw_output": "{}"} for i in range(1, 201)],
        })
        generation_common = {
            "cases": 24, "evaluation_dataset_sha256": generation_hash,
            "training_dataset_sha256": train_hash, "evaluation_ai_reviewed": True,
            "evaluation_reviewed": False, "quality_claim_eligible": False,
            "generation_config": generation_config,
            "blind_review_packet": [{"case_id": f"generation-{i:04d}", "prompt": "prompt", "raw_output": "{}"} for i in range(1, 25)],
        }
        report("baseline_generation_eval.json", {
            **generation_common, "model_id": context["model_id"],
            "requested_model_revision": context["model_revision"],
        })
        report("post_sft_generation_eval.json", {
            **generation_common, "model_id": "artifacts/ai_curated_runs/test-run/mossez_sft",
        })
        report("generation_comparison.json", {
            "cases": 24, "evaluation_dataset_sha256": generation_hash,
            "training_dataset_sha256": train_hash, "generation_config": generation_config,
            "quality_claim_eligible": False,
        })
        report("checkpoint_package_size.json", {
            "file_count": 3, "total_bytes": 300, "weight_bytes": 100,
            "status": "unquantized research checkpoint; not final mobile package",
        })
        report("checkpoint_package_audit.json", {
            "required_files_present": True, "recognized_weights_present": True,
            "total_bytes": 300, "weight_bytes": 100,
        })
        report("checkpoint_reload_audit.json", {
            "reload_verified": True, "quality_claim_eligible": False,
            "tokenizer_sha256": "c" * 64,
        })
        report("mossez_sft/n1_training_metadata.json", {
            "training_reviewed": False, "training_ai_reviewed": True,
            "resolved_model_revision": context["model_revision"],
            "training_dataset_sha256": train_hash, "total_reviewed_examples": 128,
            "best_model_checkpoint_exists": True, "saved_tokenizer_sha256": "c" * 64,
        })
        packet_rows = []
        mapping_rows = []
        for source, count in (("classification", 200), ("generation", 24)):
            for index in range(count):
                case_id = f"{source}-{index:04d}"
                prompt = f"prompt {source} {index}"
                for phase in ("baseline", "post_sft"):
                    raw_output = f'{{"phase":"{phase}","case":{index}}}'
                    blind_id = hashlib.sha256(f"{source}:{phase}:{index}".encode()).hexdigest()[:24]
                    packet_rows.append({
                        "blind_case_id": blind_id, "case_type": source,
                        "prompt": prompt, "raw_output": raw_output,
                    })
                    mapping_rows.append({
                        "blind_case_id": blind_id, "phase": phase,
                        "case_type": source, "case_id": case_id,
                        "raw_output_sha256": hashlib.sha256(raw_output.encode()).hexdigest(),
                    })
        (root / "gpt_blind_review_packet.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in packet_rows), encoding="utf-8"
        )
        report("gpt_review_unblind_map.json", {
            "protocol_version": "gpt.expert.review.unblind-map.v1",
            "run_id": context["run_id"], "cases": 448,
            "blind_review_complete": False, "quality_claim_eligible": False,
            "mapping": mapping_rows,
        })
        files = []
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            files.append({
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        (root / "run_manifest.json").write_text(json.dumps({
            **context, "files": files, "file_count": len(files),
        }), encoding="utf-8")
        return root

    def rewrite_manifest(self, root, mutate):
        path = root / "run_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        mutate(manifest)
        path.write_text(json.dumps(manifest), encoding="utf-8")

    def test_valid_bundle_and_expected_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            report = verify_run_bundle(root, "a" * 64)
            self.assertTrue(report["verified"])
            self.assertEqual(report["file_count"], len(json.loads((root / "run_manifest.json").read_text(encoding="utf-8"))["files"]))
            self.assertFalse(report["quality_claim_eligible"])

    def test_rejects_missing_or_extra_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            (root / "source" / "scripts" / "train.py").unlink()
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                verify_run_bundle(root)
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            (root / "unexpected.txt").write_text("unexpected", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                verify_run_bundle(root)

    def test_rejects_duplicate_and_case_colliding_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            self.rewrite_manifest(root, lambda m: m["files"].append(dict(m["files"][0])))
            with self.assertRaisesRegex(ValueError, "duplicate or case-colliding"):
                verify_run_bundle(root)
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            self.rewrite_manifest(root, lambda m: m["files"].append({
                "path": "RUN_CONTEXT.JSON", "size_bytes": 1, "sha256": "d" * 64
            }))
            with self.assertRaisesRegex(ValueError, "duplicate or case-colliding"):
                verify_run_bundle(root)

    def test_rejects_traversal_and_noncanonical_paths(self):
        for bad in ("../escape", "/absolute", "source//file", "source/./file", "source\\file"):
            with self.subTest(path=bad), tempfile.TemporaryDirectory() as directory:
                root = self.make_bundle(Path(directory) / "bundle")
                self.rewrite_manifest(root, lambda m: m["files"].__setitem__(0, {
                    "path": bad, "size_bytes": 1, "sha256": "d" * 64
                }))
                with self.assertRaisesRegex(ValueError, "canonical POSIX relative path|canonical and relative"):
                    verify_run_bundle(root)

    def test_rejects_size_or_hash_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            (root / "source" / "scripts" / "train.py").write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "size mismatch|SHA-256 mismatch"):
                verify_run_bundle(root)
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            self.rewrite_manifest(root, lambda m: m["files"][0].update({"sha256": "d" * 64}))
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                verify_run_bundle(root)

    def test_rejects_wrong_expected_commit_and_dirty_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            with self.assertRaisesRegex(ValueError, "does not match the expected source commit"):
                verify_run_bundle(root, "f" * 64)
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            context = json.loads((root / "run_context.json").read_text(encoding="utf-8"))
            context["git_worktree_clean"] = False
            (root / "run_context.json").write_text(json.dumps(context), encoding="utf-8")
            self.rewrite_manifest(root, lambda m: m.update({"git_worktree_clean": False}))
            with self.assertRaisesRegex(ValueError, "dirty Git worktree"):
                verify_run_bundle(root)

    def test_rejects_symlinked_files_and_root(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            root = self.make_bundle(parent / "bundle")
            external = parent / "external"
            external.write_text("outside", encoding="utf-8")
            (root / "external-link").symlink_to(external)
            with self.assertRaisesRegex(ValueError, "contains a symlink"):
                verify_run_bundle(root)
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            root = self.make_bundle(parent / "bundle")
            alias = parent / "alias"
            alias.symlink_to(root, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "run bundle root path contains a symlink"):
                verify_run_bundle(alias)


    def test_rejects_unapproved_model_revision_or_dataset_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            context = json.loads((root / "run_context.json").read_text(encoding="utf-8"))
            context["model_revision"] = "9" * 40
            (root / "run_context.json").write_text(json.dumps(context), encoding="utf-8")
            self.rewrite_manifest(root, lambda m: m.update({"model_revision": "9" * 40}))
            with self.assertRaisesRegex(ValueError, "approved immutable candidate revision"):
                verify_run_bundle(root)
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            context = json.loads((root / "run_context.json").read_text(encoding="utf-8"))
            context["train_dataset_sha256"] = "invalid"
            (root / "run_context.json").write_text(json.dumps(context), encoding="utf-8")
            self.rewrite_manifest(root, lambda m: m.update({"train_dataset_sha256": "invalid"}))
            with self.assertRaisesRegex(ValueError, "dataset SHA-256"):
                verify_run_bundle(root)


    def test_rejects_duplicate_json_object_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            manifest = (root / "run_manifest.json").read_text(encoding="utf-8")
            count = json.loads(manifest)["file_count"]
            (root / "run_manifest.json").write_text(
                manifest.replace(f'"file_count": {count}', f'"file_count": {count}, "file_count": {count}'),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate JSON object key"):
                verify_run_bundle(root)

    def test_rejects_dataset_file_hash_not_bound_to_context(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            context_path = root / "run_context.json"
            context = json.loads(context_path.read_text(encoding="utf-8"))
            context["train_dataset_sha256"] = "9" * 64
            context_path.write_text(json.dumps(context), encoding="utf-8")
            def update_context_binding(manifest):
                manifest["train_dataset_sha256"] = "9" * 64
                item = next(entry for entry in manifest["files"] if entry["path"] == "run_context.json")
                item["size_bytes"] = context_path.stat().st_size
                item["sha256"] = hashlib.sha256(context_path.read_bytes()).hexdigest()
            self.rewrite_manifest(root, update_context_binding)
            with self.assertRaisesRegex(ValueError, "dataset file is missing or not bound"):
                verify_run_bundle(root)




    def test_rejects_blind_packet_prompt_drift_between_phases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            packet_path = root / "gpt_blind_review_packet.jsonl"
            rows = [json.loads(line) for line in packet_path.read_text(encoding="utf-8").splitlines()]
            mapping = json.loads((root / "gpt_review_unblind_map.json").read_text(encoding="utf-8"))["mapping"]
            first = mapping[0]
            paired = next(item for item in mapping if item["case_type"] == first["case_type"] and item["case_id"] == first["case_id"] and item["phase"] != first["phase"])
            by_id = {row["blind_case_id"]: row for row in rows}
            by_id[paired["blind_case_id"]]["prompt"] = "changed prompt"
            packet_path.write_text(
                "".join(json.dumps(item) + "\\n" for item in rows),
                encoding="utf-8",
            )
            manifest_path = root / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entry = next(item for item in manifest["files"] if item["path"] == "gpt_blind_review_packet.jsonl")
            entry["size_bytes"] = packet_path.stat().st_size
            entry["sha256"] = hashlib.sha256(packet_path.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "paired baseline/post-SFT prompts differ"):
                verify_run_bundle(root)

    def test_rejects_tampered_blind_review_mapping_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            map_path = root / "gpt_review_unblind_map.json"
            payload = json.loads(map_path.read_text(encoding="utf-8"))
            payload["mapping"][0]["raw_output_sha256"] = "d" * 64
            map_path.write_text(json.dumps(payload), encoding="utf-8")
            manifest_path = root / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entry = next(item for item in manifest["files"] if item["path"] == "gpt_review_unblind_map.json")
            entry["size_bytes"] = map_path.stat().st_size
            entry["sha256"] = hashlib.sha256(map_path.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "raw output hash mismatch"):
                verify_run_bundle(root)

    def test_rejects_missing_or_inconsistent_evaluation_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            (root / "post_sft_generation_eval.json").unlink()
            manifest_path = root / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["files"] = [item for item in manifest["files"] if item["path"] != "post_sft_generation_eval.json"]
            manifest["file_count"] = len(manifest["files"])
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lacks required evaluation/checkpoint artifacts"):
                verify_run_bundle(root)
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            report_path = root / "post_sft_eval.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["evaluation_dataset_sha256"] = "d" * 64
            report_path.write_text(json.dumps(report), encoding="utf-8")
            manifest_path = root / "run_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entry = next(item for item in manifest["files"] if item["path"] == "post_sft_eval.json")
            entry["size_bytes"] = report_path.stat().st_size
            entry["sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "evaluation dataset SHA-256 mismatch"):
                verify_run_bundle(root)

    def test_rejects_manifest_that_lists_itself_or_has_wrong_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            self.rewrite_manifest(root, lambda m: m["files"].append({
                "path": "run_manifest.json", "size_bytes": 1, "sha256": "d" * 64
            }))
            with self.assertRaisesRegex(ValueError, "must not list itself"):
                verify_run_bundle(root)
        with tempfile.TemporaryDirectory() as directory:
            root = self.make_bundle(Path(directory) / "bundle")
            self.rewrite_manifest(root, lambda m: m.update({"file_count": 999}))
            with self.assertRaisesRegex(ValueError, "file_count"):
                verify_run_bundle(root)


if __name__ == "__main__":
    unittest.main(verbosity=2)
