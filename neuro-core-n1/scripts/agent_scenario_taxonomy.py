"""Validate the NEURO CORE agent scenario taxonomy without generating traces."""
import argparse
import json
from pathlib import Path

from validate_data import strict_json_loads

VERSION = "core.agent.scenario-taxonomy.v1"


def validate_taxonomy(data):
    if not isinstance(data, dict):
        raise ValueError("taxonomy must be an object")
    required = {"version", "status", "quality_claim_eligible", "split_policy",
                "capabilities", "required_coverage", "benchmark_controls"}
    if set(data) != required:
        raise ValueError("taxonomy root fields do not match v1")
    if data["version"] != VERSION:
        raise ValueError("unsupported taxonomy version")
    if data["status"] != "design_only_no_trace_data":
        raise ValueError("taxonomy status must remain design_only_no_trace_data")
    if data["quality_claim_eligible"] is not False:
        raise ValueError("quality claims must remain disabled")

    policy = data["split_policy"]
    policy_keys = {"train", "eval", "leakage_rule", "synthetic_policy"}
    if not isinstance(policy, dict) or set(policy) != policy_keys:
        raise ValueError("invalid split_policy")
    for key in policy_keys:
        if not isinstance(policy[key], str) or not policy[key].strip():
            raise ValueError(f"split_policy.{key} must be non-empty text")

    capabilities = data["capabilities"]
    if not isinstance(capabilities, list) or not capabilities:
        raise ValueError("capabilities must be a non-empty list")
    capability_ids, train_families, eval_families = set(), set(), set()
    for index, item in enumerate(capabilities):
        if not isinstance(item, dict) or set(item) != {"id", "description", "families"}:
            raise ValueError(f"capabilities[{index}] has invalid fields")
        cid, desc, families = item["id"], item["description"], item["families"]
        if not isinstance(cid, str) or not cid.strip() or len(cid) > 100:
            raise ValueError(f"capabilities[{index}].id is invalid")
        if cid in capability_ids:
            raise ValueError(f"duplicate capability id: {cid}")
        capability_ids.add(cid)
        if not isinstance(desc, str) or not desc.strip() or len(desc) > 500:
            raise ValueError(f"capabilities[{index}].description is invalid")
        if not isinstance(families, list) or len(families) != 2:
            raise ValueError(f"capabilities[{index}] must define exactly train and eval families")
        train, ev = families
        if not isinstance(train, str) or not train.endswith(".train") or not isinstance(ev, str) or not ev.endswith(".eval"):
            raise ValueError(f"capability {cid} must use .train and .eval family suffixes")
        if train in train_families or ev in eval_families:
            raise ValueError(f"duplicate scenario family in capability inventory: {cid}")
        train_families.add(train)
        eval_families.add(ev)
    if train_families & eval_families:
        raise ValueError("scenario family leakage in taxonomy")

    coverage = data["required_coverage"]
    coverage_keys = {"train", "eval", "balancing", "holdout"}
    if not isinstance(coverage, dict) or set(coverage) != coverage_keys:
        raise ValueError("invalid required_coverage")
    for key in coverage_keys:
        if not isinstance(coverage[key], str) or not coverage[key].strip():
            raise ValueError(f"required_coverage.{key} must be non-empty text")

    controls = data["benchmark_controls"]
    control_keys = {"stale_after_ms", "freeze_before_scoring", "confidence"}
    if not isinstance(controls, dict) or set(controls) != control_keys:
        raise ValueError("invalid benchmark_controls")
    stale = controls["stale_after_ms"]
    if isinstance(stale, bool) or not isinstance(stale, int) or stale <= 0:
        raise ValueError("stale_after_ms must be a positive integer")
    freeze = controls["freeze_before_scoring"]
    if not isinstance(freeze, list) or not freeze or any(not isinstance(x, str) or not x.strip() for x in freeze):
        raise ValueError("freeze_before_scoring must be a non-empty list of text")
    if len(set(freeze)) != len(freeze):
        raise ValueError("freeze_before_scoring contains duplicates")
    if not isinstance(controls["confidence"], str) or not controls["confidence"].strip():
        raise ValueError("confidence semantics warning is required")
    return {"capabilities": len(capability_ids), "train_families": len(train_families),
            "eval_families": len(eval_families), "quality_claim_eligible": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("taxonomy", type=Path)
    args = parser.parse_args()
    data = strict_json_loads(args.taxonomy.read_text(encoding="utf-8"))
    print(json.dumps(validate_taxonomy(data), sort_keys=True))


if __name__ == "__main__":
    main()
