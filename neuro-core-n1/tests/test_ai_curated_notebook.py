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

    def test_notebook_uses_isolated_feature_branch_and_explicit_ai_opt_in(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "N1_AI_CURATED_SFT_TRAINING.ipynb"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        source = "\n".join(
            "".join(cell.get("source", []))
            for cell in notebook["cells"] if cell.get("cell_type") == "code"
        )
        self.assertIn("feature/core-evolution", source)
        self.assertIn("--allow-ai-reviewed", source)
        self.assertIn("train_ai_reviewed_v2.jsonl", source)
        self.assertIn("len(train_rows) == 96", source)
        self.assertIn("training_reviewed') is False", source)
        self.assertIn("quality_claim_eligible') is False", source)
        self.assertNotIn("git', '-C', str(REPO), 'reset', '--hard", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
