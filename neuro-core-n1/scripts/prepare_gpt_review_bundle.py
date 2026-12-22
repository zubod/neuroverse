#!/usr/bin/env python3
"""Create paired, anonymized GPT expert-review packets from baseline and post-SFT reports."""

import argparse
import hashlib
import json
import random
from pathlib import Path


def strict_load(path):
    def pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs)


def load_packet(path, expected_count, label):
    report = strict_load(path)
    packet = report.get("blind_review_packet")
    if not isinstance(packet, list) or len(packet) != expected_count:
        raise ValueError(f"{label}: expected {expected_count} blind review cases")
    result = {}
    for item in packet:
        if not isinstance(item, dict) or set(item) != {"case_id", "prompt", "raw_output"}:
            raise ValueError(f"{label}: malformed blind review case")
        case_id = item["case_id"]
        if not isinstance(case_id, str) or not case_id or case_id in result:
            raise ValueError(f"{label}: duplicate or invalid case_id")
        if not isinstance(item["prompt"], str) or not item["prompt"].strip():
            raise ValueError(f"{label}: prompt must be non-empty text")
        if not isinstance(item["raw_output"], str) or not item["raw_output"].strip():
            raise ValueError(f"{label}: raw_output must be non-empty text")
        result[case_id] = item
    return result, report


def create_blind_review_bundle(
    baseline_classification,
    post_classification,
    baseline_generation,
    post_generation,
    run_id,
    output_packet,
    output_map,
):
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")

    sources = (
        ("classification", baseline_classification, post_classification, 200),
        ("generation", baseline_generation, post_generation, 24),
    )
    packet_rows = []
    mapping = []
    seen_blind_ids = set()

    for source, baseline_path, post_path, expected_count in sources:
        baseline, baseline_report = load_packet(baseline_path, expected_count, f"{source} baseline")
        post, post_report = load_packet(post_path, expected_count, f"{source} post-SFT")
        if set(baseline) != set(post):
            raise ValueError(f"{source}: baseline/post case ID sets differ")
        for case_id in sorted(baseline):
            before = baseline[case_id]
            after = post[case_id]
            if before["prompt"] != after["prompt"]:
                raise ValueError(f"{source}: prompt changed between baseline and post-SFT for {case_id}")
            for phase, item in (("baseline", before), ("post_sft", after)):
                material = "\\0".join((run_id, source, phase, case_id, item["raw_output"]))
                blind_id = hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]
                if blind_id in seen_blind_ids:
                    raise ValueError("blind case ID collision")
                seen_blind_ids.add(blind_id)
                packet_rows.append({
                    "blind_case_id": blind_id,
                    "case_type": source,
                    "prompt": item["prompt"],
                    "raw_output": item["raw_output"],
                })
                mapping.append({
                    "blind_case_id": blind_id,
                    "phase": phase,
                    "case_type": source,
                    "case_id": case_id,
                    "raw_output_sha256": hashlib.sha256(item["raw_output"].encode("utf-8")).hexdigest(),
                })

    seed = int(hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16], 16)
    random.Random(seed).shuffle(packet_rows)
    random.Random(seed).shuffle(mapping)
    Path(output_packet).write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\\n" for row in packet_rows),
        encoding="utf-8",
    )
    map_payload = {
        "protocol_version": "gpt.expert.review.unblind-map.v1",
        "run_id": run_id,
        "cases": len(mapping),
        "blind_review_complete": False,
        "quality_claim_eligible": False,
        "mapping": mapping,
    }
    Path(output_map).write_text(json.dumps(map_payload, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
    return {
        "packet_cases": len(packet_rows),
        "classification_cases": 400,
        "generation_cases": 48,
        "blind": True,
        "quality_claim_eligible": False,
        "packet_path": str(output_packet),
        "mapping_path": str(output_map),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-classification", required=True)
    parser.add_argument("--post-classification", required=True)
    parser.add_argument("--baseline-generation", required=True)
    parser.add_argument("--post-generation", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-packet", required=True)
    parser.add_argument("--output-map", required=True)
    args = parser.parse_args()
    result = create_blind_review_bundle(
        args.baseline_classification,
        args.post_classification,
        args.baseline_generation,
        args.post_generation,
        args.run_id,
        args.output_packet,
        args.output_map,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
