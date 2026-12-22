import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prepare_gpt_review_bundle import create_blind_review_bundle


class PrepareGPTReviewBundleTests(unittest.TestCase):
    def make_reports(self, root):
        paths = {}
        for source, count in (("classification", 200), ("generation", 24)):
            for phase in ("baseline", "post"):
                key = f"{phase}_{source}"
                packet = []
                for index in range(count):
                    packet.append({
                        "case_id": f"{source}-{index:04d}",
                        "prompt": f"prompt {source} {index}",
                        "raw_output": f'{{"phase":"{phase}","case":{index}}}',
                    })
                path = root / f"{key}.json"
                path.write_text(json.dumps({
                    "cases": count,
                    "blind_review_packet": packet,
                    "quality_claim_eligible": False,
                }), encoding="utf-8")
                paths[key] = path
        return paths

    def run_builder(self, paths, root):
        return create_blind_review_bundle(
            paths["baseline_classification"],
            paths["post_classification"],
            paths["baseline_generation"],
            paths["post_generation"],
            "test-run-001",
            root / "gpt_blind_review_packet.jsonl",
            root / "gpt_review_unblind_map.json",
        )

    def test_builds_448_blinded_cases_and_separate_unblind_map(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = self.make_reports(root)
            result = self.run_builder(paths, root)
            packet = [json.loads(line) for line in (root / "gpt_blind_review_packet.jsonl").read_text(encoding="utf-8").splitlines()]
            mapping = json.loads((root / "gpt_review_unblind_map.json").read_text(encoding="utf-8"))
            self.assertEqual(result["packet_cases"], 448)
            self.assertEqual(result["classification_cases"], 400)
            self.assertEqual(result["generation_cases"], 48)
            self.assertTrue(result["blind"])
            self.assertFalse(result["quality_claim_eligible"])
            self.assertEqual(len(packet), 448)
            self.assertEqual(len(mapping["mapping"]), 448)
            self.assertFalse(mapping["blind_review_complete"])
            self.assertFalse(mapping["quality_claim_eligible"])
            self.assertEqual(set(packet[0]), {"blind_case_id", "case_type", "prompt", "raw_output"})
            self.assertNotIn("phase", packet[0])
            self.assertNotIn("case_id", packet[0])
            self.assertEqual({row["case_type"] for row in packet}, {"classification", "generation"})
            self.assertEqual(len({row["blind_case_id"] for row in packet}), 448)

    def test_unblind_map_binds_raw_output_hash_and_phase(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = self.make_reports(root)
            self.run_builder(paths, root)
            packet = {row["blind_case_id"]: row for row in (
                json.loads(line) for line in (root / "gpt_blind_review_packet.jsonl").read_text(encoding="utf-8").splitlines()
            )}
            mapping = json.loads((root / "gpt_review_unblind_map.json").read_text(encoding="utf-8"))["mapping"]
            for entry in mapping:
                self.assertIn(entry["phase"], {"baseline", "post_sft"})
                raw = packet[entry["blind_case_id"]]["raw_output"]
                self.assertEqual(entry["raw_output_sha256"], hashlib.sha256(raw.encode("utf-8")).hexdigest())

    def test_rejects_prompt_drift_between_baseline_and_post(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = self.make_reports(root)
            report = json.loads(paths["post_classification"].read_text(encoding="utf-8"))
            report["blind_review_packet"][0]["prompt"] = "changed prompt"
            paths["post_classification"].write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "prompt changed"):
                self.run_builder(paths, root)

    def test_rejects_missing_case_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = self.make_reports(root)
            report = json.loads(paths["post_generation"].read_text(encoding="utf-8"))
            report["blind_review_packet"].pop()
            paths["post_generation"].write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected 24"):
                self.run_builder(paths, root)

    def test_rejects_duplicate_case_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = self.make_reports(root)
            report = json.loads(paths["baseline_classification"].read_text(encoding="utf-8"))
            report["blind_review_packet"][1]["case_id"] = report["blind_review_packet"][0]["case_id"]
            paths["baseline_classification"].write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate or invalid case_id"):
                self.run_builder(paths, root)

    def test_packet_order_is_reproducible_for_same_run_id(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            paths = self.make_reports(root)
            first = self.run_builder(paths, root)
            first_bytes = (root / "gpt_blind_review_packet.jsonl").read_bytes()
            self.run_builder(paths, root)
            self.assertEqual(first_bytes, (root / "gpt_blind_review_packet.jsonl").read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=2)
