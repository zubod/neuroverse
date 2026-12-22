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
        (root / "run_context.json").write_text(json.dumps({
            "run_id": "test-run",
            "repository": "zubod/neuroverse",
            "branch": "feature/core-evolution",
            "git_commit": "a" * 64,
            "git_tree_sha": "b" * 64,
            "git_remote_url": "https://github.com/zubod/neuroverse.git",
            "git_worktree_clean": True,
            "model_id": "mossez-systems/Mossez-100M-Instruct",
            "model_revision": "c" * 64,
        }), encoding="utf-8")
        files = []
        for path in sorted(p for p in root.rglob("*") if p.is_file()):
            files.append({
                "path": path.relative_to(root).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
        context = json.loads((root / "run_context.json").read_text(encoding="utf-8"))
        (root / "run_manifest.json").write_text(json.dumps({
            **context,
            "files": files,
            "file_count": len(files),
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
            self.assertEqual(report["file_count"], 2)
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
            # Refresh the context file's manifest digest so the provenance guard is exercised first.
            self.rewrite_manifest(root, lambda m: m["files"][1].update({
                "size_bytes": (root / "run_context.json").stat().st_size,
                "sha256": hashlib.sha256((root / "run_context.json").read_bytes()).hexdigest(),
            }))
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
