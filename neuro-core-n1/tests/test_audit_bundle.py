import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from audit_bundle import inventory_package


class PackageAuditTests(unittest.TestCase):
    def make_package(self, root):
        (root / "config.json").write_text('{"model_type":"test"}', encoding="utf-8")
        (root / "tokenizer.json").write_text('{"version":"1.0"}', encoding="utf-8")
        (root / "model.safetensors").write_bytes(b"weights")

    def test_inventory_reports_total_and_weight_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_package(root)
            report = inventory_package(root)
            self.assertTrue(report["required_files_present"])
            self.assertTrue(report["recognized_weights_present"])
            self.assertEqual(report["weight_bytes"], len(b"weights"))
            self.assertEqual(report["total_bytes"], sum(p.stat().st_size for p in root.iterdir()))

    def test_rejects_missing_tokenizer_or_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required"):
                inventory_package(root)
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing recognized model weights"):
                inventory_package(root)

    def test_rejects_empty_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_package(root)
            (root / "tokenizer.json").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "empty files"):
                inventory_package(root)

    def test_rejects_symlinked_package_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_package(root)
            outside = root.parent / (root.name + "-outside")
            outside.write_bytes(b"external")
            try:
                (root / "external.bin").symlink_to(outside)
                with self.assertRaisesRegex(ValueError, "symlinks"):
                    inventory_package(root)
            finally:
                outside.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
