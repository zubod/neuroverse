import ast
import json
import unittest
from pathlib import Path


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "notebooks"
    / "review_n1_observed_telemetry.ipynb"
)


class ObservedTelemetryReviewNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.code_cells = [
            "".join(cell.get("source", []))
            for cell in cls.notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        ]
        cls.review_ui = next(
            source for source in cls.code_cells if "class N1ReviewUI:" in source
        )
        cls.export_cell = next(
            source for source in cls.code_cells if "reviewed_rows = review_ui.reviewed" in source
        )
        cls.setup_cell = next(
            source for source in cls.code_cells if "source_reports = {}" in source
        )

    def test_notebook_is_valid_and_review_ui_cell_parses(self):
        self.assertEqual(self.notebook.get("nbformat"), 4)
        ast.parse(self.review_ui)

    def test_review_is_blind_to_existing_task_plan_and_outcome(self):
        render = self.review_ui.split("    def render(self):", 1)[1].split(
            "    def save_progress(self):", 1
        )[0]
        self.assertIn("'pre_decision_telemetry':candidate['input_context']", render)
        self.assertNotIn("selection_context", render)
        self.assertNotIn("observed_plan", render)
        self.assertNotIn("observed_result", render)
        self.assertNotIn("observed_signal", render)

    def test_reason_and_hypothesis_are_not_prefilled(self):
        self.assertNotIn("self.reason.value=reason", self.review_ui)
        self.assertNotIn("self.hypothesis.value=hypothesis", self.review_ui)
        self.assertIn("len(reason)<15", self.review_ui)
        self.assertIn("len(hypothesis)<15", self.review_ui)
        self.assertIn("len(rationale)<30", self.review_ui)
        self.assertIn("len(reviewer)<2", self.review_ui)
        self.assertIn("'@' in reviewer", self.review_ui)

    def test_each_next_candidate_starts_with_blank_decision_fields(self):
        self.assertIn("def reset_form(self):", self.review_ui)
        for field in (
            "self.task.value=''",
            "self.reason.value=''",
            "self.hypothesis.value=''",
            "self.rationale.value=''",
            "self.exclude_reason.value=''",
        ):
            self.assertIn(field, self.review_ui)
        self.assertEqual(self.review_ui.count("self.reset_form()"), 3)

    def test_exclusion_requires_and_records_human_reason(self):
        self.assertIn("self.exclude_reason = widgets.Textarea", self.review_ui)
        self.assertIn("self.exclude_reason,", self.review_ui)
        self.assertIn("reason=self.exclude_reason.value.strip()", self.review_ui)
        self.assertIn("'reason':reason", self.review_ui)

    def test_export_cell_parses_and_bundles_provenance_and_checksums(self):
        ast.parse(self.export_cell)
        for field in (
            "'schema': 'neuro.core.n1_human_review_bundle.v1'",
            "'source_reports': [",
            "for summary in extraction_summary['source_reports']",
            "'sha256': hashlib.sha256(train_bytes).hexdigest()",
            "'reviewer_aliases':",
            "'initial_training_gate_passed':",
            "The raw diagnostic report is not included;",
            "review_manifest.json",
        ):
            self.assertIn(field, self.export_cell)

    def test_multiple_source_reports_are_imported_without_silent_drops(self):
        self.assertIn("for uploaded_name, content in uploaded.items()", self.setup_cell)
        self.assertIn("Duplicate candidate across uploaded reports", self.setup_cell)
        self.assertIn("source_reports[summary['source_report_sha256']]", self.setup_cell)

    def test_approved_row_has_source_bound_human_audit(self):
        for field in (
            "'reviewer':reviewer",
            "'reviewer_type':'human'",
            "'reviewed_at':datetime.now(timezone.utc).isoformat()",
            "'rationale':rationale",
            "'source_reference':source_reference",
            "'source_type':'observed_telemetry'",
            "'source_group_id':candidate['source_group_id']",
            "'review_status':'reviewed'",
            "'synthetic':False",
        ):
            self.assertIn(field, self.review_ui)


if __name__ == "__main__":
    unittest.main(verbosity=2)
