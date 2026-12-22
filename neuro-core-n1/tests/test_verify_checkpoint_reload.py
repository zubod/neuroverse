import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from verify_checkpoint_reload import validate_checkpoint_metadata, sha256_file


class CheckpointReloadMetadataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "package"
        self.best = self.root / "checkpoint-1"
        self.best.mkdir(parents=True)
        self.weight_bytes = b"same-selected-checkpoint-weights"
        (self.best / "model.safetensors").write_bytes(self.weight_bytes)
        (self.root / "model.safetensors").write_bytes(self.weight_bytes)
        (self.root / "config.json").write_text("{}", encoding="utf-8")
        (self.root / "tokenizer.json").write_text('{"version":"1"}', encoding="utf-8")
        weight_hash = hashlib.sha256(self.weight_bytes).hexdigest()
        tokenizer_hash = sha256_file(self.root / "tokenizer.json")
        self.metadata = {
            "status": "research_checkpoint_not_mobile_release",
            "best_model_checkpoint_exists": True,
            "best_model_checkpoint": "checkpoint-1",
            "best_checkpoint_weights_sha256": weight_hash,
            "exported_weights_sha256": weight_hash,
            "best_model_checkpoint_policy": "validation_loss_minimum; path relative to output_dir",
            "training_dataset_sha256": "a" * 64,
            "saved_tokenizer_sha256": tokenizer_hash,
        }
        self.metadata["exported_package_files"] = [
            {"path": name, "size_bytes": (self.root / name).stat().st_size,
             "sha256": sha256_file(self.root / name)}
            for name in ("config.json", "tokenizer.json", "model.safetensors")
        ]

    def tearDown(self):
        self.temp.cleanup()

    def test_valid_package_and_checkpoint_hash_binding(self):
        candidate, tokenizer_hash = validate_checkpoint_metadata(self.root, self.metadata)
        self.assertEqual(candidate, self.best.resolve())
        self.assertEqual(tokenizer_hash, self.metadata["saved_tokenizer_sha256"])


    def test_symlinked_metadata_file_is_rejected(self):
        metadata_path = self.root / "n1_training_metadata.json"
        external = self.root.parent / "external-metadata.json"
        external.write_text("{}", encoding="utf-8")
        metadata_path.symlink_to(external)
        with self.assertRaisesRegex(ValueError, "metadata file must not be a symlink"):
            validate_checkpoint_metadata(self.root, self.metadata)

    def test_config_tampering_is_rejected_by_package_manifest(self):
        (self.root / "config.json").write_text('{"model_type":"tampered"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "package file size mismatch|package file SHA-256 mismatch"):
            validate_checkpoint_metadata(self.root, self.metadata)

    def test_unmanifested_root_file_is_rejected(self):
        (self.root / "unexpected.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "package file inventory mismatch"):
            validate_checkpoint_metadata(self.root, self.metadata)

    def test_missing_manifested_file_is_rejected(self):
        (self.root / "config.json").unlink()
        with self.assertRaisesRegex(ValueError, "package file inventory mismatch"):
            validate_checkpoint_metadata(self.root, self.metadata)

    def test_duplicate_package_manifest_path_is_rejected(self):
        self.metadata["exported_package_files"].append(dict(self.metadata["exported_package_files"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate paths"):
            validate_checkpoint_metadata(self.root, self.metadata)

    def test_exported_weight_tampering_is_rejected(self):
        (self.root / "model.safetensors").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "size mismatch|SHA-256 mismatch|do not match"):
            validate_checkpoint_metadata(self.root, self.metadata)

    def test_metadata_weight_hash_tampering_is_rejected(self):
        self.metadata["exported_weights_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "differs from training metadata"):
            validate_checkpoint_metadata(self.root, self.metadata)

    def test_malformed_training_hash_is_rejected(self):
        self.metadata["training_dataset_sha256"] = "not-a-hash"
        with self.assertRaisesRegex(ValueError, "training dataset SHA-256"):
            validate_checkpoint_metadata(self.root, self.metadata)

    def test_checkpoint_path_escape_is_rejected(self):
        self.metadata["best_model_checkpoint"] = "../outside"
        with self.assertRaisesRegex(ValueError, "escapes checkpoint root"):
            validate_checkpoint_metadata(self.root, self.metadata)

    def test_symlinked_exported_weights_are_rejected(self):
        exported = self.root / "model.safetensors"
        exported.unlink()
        target = self.root / "external-weights.bin"
        target.write_bytes(self.weight_bytes)
        exported.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "exactly one recognized root weight file"):
            validate_checkpoint_metadata(self.root, self.metadata)

    def test_symlinked_checkpoint_root_is_rejected(self):
        alias = self.root.parent / "package-alias"
        alias.symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "checkpoint root path contains a symlink"):
            validate_checkpoint_metadata(alias, self.metadata)

    def test_symlinked_parent_of_checkpoint_root_is_rejected(self):
        alias_parent = self.root.parent / "parent-alias"
        alias_parent.symlink_to(self.root.parent, target_is_directory=True)
        aliased_root = alias_parent / self.root.name
        with self.assertRaisesRegex(ValueError, "checkpoint root path contains a symlink"):
            validate_checkpoint_metadata(aliased_root, self.metadata)

    def test_symlinked_checkpoint_path_component_is_rejected(self):
        alias = self.root / "checkpoint-alias"
        alias.symlink_to(self.best, target_is_directory=True)
        self.metadata["best_model_checkpoint"] = "checkpoint-alias"
        with self.assertRaisesRegex(ValueError, "path contains a symlink"):
            validate_checkpoint_metadata(self.root, self.metadata)

    def test_tokenizer_tampering_is_rejected(self):
        (self.root / "tokenizer.json").write_text('{"version":"2"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "package file SHA-256 mismatch|tokenizer SHA-256 mismatch"):
            validate_checkpoint_metadata(self.root, self.metadata)


if __name__ == "__main__":
    unittest.main(verbosity=2)
