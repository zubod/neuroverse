import ast
import json
import unittest
from pathlib import Path


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "NEURO_CORE_REVIEWED_DATA_RECOVERY.ipynb"
)


class ReviewedDatasetRecoveryNotebookTests(unittest.TestCase):
    def test_notebook_is_valid_json_and_has_recovery_cells(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(notebook.get("nbformat"), 4)
        code_cells = [
            "".join(cell.get("source", []))
            for cell in notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        ]
        self.assertTrue(code_cells)
        recovery = next((source for source in code_cells if "drive.mount" in source), None)
        self.assertIsNotNone(recovery)
        ast.parse(recovery)

    def test_recovery_notebook_scans_exact_reviewed_datasets_without_training(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        )
        self.assertIn("train_reviewed_v4.jsonl", source)
        self.assertIn("eval_reviewed_v1.jsonl", source)
        self.assertIn("train_eval_exact_overlap", source)
        self.assertIn("training_started", source)
        self.assertIn('os.walk("/content")', source)
        self.assertIn("files.upload()", source)
        self.assertIn("device_upload:", source)
        self.assertNotIn("NEURO_CORE_RECOVERY_20261220_151615.zip", source)
        self.assertNotIn("NEURO_CORE_RECOVERY_20261220_151859.zip", source)
        self.assertNotIn("raw.githubusercontent.com/zubod/neuroverse/recovery/colab-archives", source)
        self.assertNotIn("train_task_classifier.py", source)
        self.assertNotIn("subprocess.run", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
