import ast
import json
import unittest
from pathlib import Path


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "review_n1_observed_telemetry_eval.ipynb"


class ObservedTelemetryEvalNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.code_cells = [
            "".join(cell["source"])
            for cell in cls.notebook["cells"]
            if cell.get("cell_type") == "code"
        ]
        for source in cls.code_cells:
            python_only = "\n".join(line for line in source.splitlines() if not line.startswith("!"))
            ast.parse(python_only)
        cls.setup = next(source for source in cls.code_cells if "source_reports = {}" in source)
        cls.review_ui = next(source for source in cls.code_cells if "class N1EvalReviewUI:" in source)
        cls.export = next(source for source in cls.code_cells if "reviewed_rows = eval_review_ui.reviewed" in source)

    def test_notebook_is_valid_and_all_code_cells_parse(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertGreaterEqual(len(self.code_cells), 3)

    def test_multiple_source_reports_are_kept_separately(self):
        self.assertIn("for uploaded_name, content in uploaded.items()", self.setup)
        self.assertIn("source_reports[summary['source_report_sha256']]", self.setup)
        self.assertIn("Duplicate candidate across uploaded reports", self.setup)

    def test_blind_view_contains_only_predecision_telemetry(self):
        safe_block = self.review_ui.split("safe = {", 1)[1].split("}", 1)[0]
        self.assertIn("candidate['input_context']", safe_block)
        for hidden in ("candidate_task", "selection_context", "observed_plan", "observed_result", "observed_signal"):
            self.assertNotIn(hidden, safe_block)

    def test_eval_label_requires_human_reason_and_exact_forbidden_classes(self):
        self.assertIn("len(rationale) < 30", self.review_ui)
        self.assertIn("len(reviewer) < 2", self.review_ui)
        self.assertIn("'@' in reviewer", self.review_ui)
        self.assertIn("'must_not': sorted(TASKS - {task})", self.review_ui)
        self.assertIn("'review_status': 'reviewed'", self.review_ui)
        self.assertIn("'reviewer_type': 'human'", self.review_ui)
        self.assertIn("'synthetic': False", self.review_ui)
        self.assertIn("'source_trace_id': candidate['source_trace_id']", self.review_ui)

    def test_decisions_are_saved_incrementally(self):
        self.assertIn("self.save_progress()", self.review_ui)
        self.assertIn("def save_progress(self):", self.review_ui)
        self.assertIn("eval_reviewed_", self.review_ui)

    def test_export_requires_200_cases_and_group_coverage(self):
        self.assertIn("len(reviewed_rows) >= 200", self.export)
        self.assertIn("counts.get(task, 0) >= 10", self.export)
        self.assertIn("len(all_groups) >= 10", self.export)
        self.assertIn("len(groups_by_task[task]) >= 2", self.export)
        self.assertIn("eval_reviewed.jsonl", self.export)
        self.assertIn("hashlib.sha256(eval_bytes).hexdigest()", self.export)
        self.assertIn("neuro.core.n1_human_eval_bundle.v1", self.export)

    def test_evaluation_export_never_creates_training_rows(self):
        self.assertNotIn("train_reviewed.jsonl", self.export)
        self.assertNotIn("messages", self.export)


if __name__ == "__main__":
    unittest.main(verbosity=2)
