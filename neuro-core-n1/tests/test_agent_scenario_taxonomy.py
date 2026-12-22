import copy
import json
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from agent_scenario_taxonomy import validate_taxonomy

TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "schemas" / "core.agent.scenario-taxonomy.v1.json"


class AgentScenarioTaxonomyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.taxonomy = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))

    def test_accepts_repository_taxonomy(self):
        result = validate_taxonomy(self.taxonomy)
        self.assertEqual(result["capabilities"], 12)
        self.assertEqual(result["train_families"], 12)
        self.assertEqual(result["eval_families"], 12)
        self.assertFalse(result["quality_claim_eligible"])

    def test_rejects_duplicate_capability_id(self):
        data = copy.deepcopy(self.taxonomy)
        data["capabilities"][1]["id"] = data["capabilities"][0]["id"]
        with self.assertRaisesRegex(ValueError, "duplicate capability"):
            validate_taxonomy(data)

    def test_rejects_train_family_without_train_suffix(self):
        data = copy.deepcopy(self.taxonomy)
        data["capabilities"][0]["families"][0] = "shared.eval"
        with self.assertRaisesRegex(ValueError, "suffixes"):
            validate_taxonomy(data)

    def test_rejects_duplicate_train_family(self):
        data = copy.deepcopy(self.taxonomy)
        data["capabilities"][1]["families"][0] = data["capabilities"][0]["families"][0]
        with self.assertRaisesRegex(ValueError, "duplicate scenario family"):
            validate_taxonomy(data)

    def test_rejects_quality_claim_enablement(self):
        data = copy.deepcopy(self.taxonomy)
        data["quality_claim_eligible"] = True
        with self.assertRaisesRegex(ValueError, "quality claims"):
            validate_taxonomy(data)

    def test_rejects_zero_staleness_threshold(self):
        data = copy.deepcopy(self.taxonomy)
        data["benchmark_controls"]["stale_after_ms"] = 0
        with self.assertRaisesRegex(ValueError, "positive integer"):
            validate_taxonomy(data)

    def test_rejects_duplicate_freeze_control(self):
        data = copy.deepcopy(self.taxonomy)
        data["benchmark_controls"]["freeze_before_scoring"].append(
            data["benchmark_controls"]["freeze_before_scoring"][0])
        with self.assertRaisesRegex(ValueError, "contains duplicates"):
            validate_taxonomy(data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
