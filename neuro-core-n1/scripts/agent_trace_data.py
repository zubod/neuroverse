"""Validate provenance-bound NEURO CORE agent traces and split manifests.

This validator never executes actions or treats synthetic data as observed results.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

from validate_data import strict_json_loads
from agent_decision import validate_agent_decision

TRACE_VERSION = "core.agent.trace.v1"
SOURCE_KINDS = {"synthetic", "simulation_observation", "human_authored", "external_dataset"}
REVIEW = {"unreviewed", "ai_reviewed", "human_reviewed", "independently_reviewed"}
STATUSES = {"success", "partial", "failure", "blocked", "unknown"}


def _text(value, field, limit=500):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{field} must be non-empty text <= {limit} chars")


def validate_trace(row):
    if not isinstance(row, dict):
        raise ValueError("trace must be an object")
    required = {"trace_version", "trace_id", "split", "source", "scenario", "state",
                "action_catalog_version", "decision", "supervisor", "executor", "outcome"}
    if set(row) != required:
        raise ValueError("trace root fields do not match core.agent.trace.v1")
    if row["trace_version"] != TRACE_VERSION:
        raise ValueError("unsupported trace version")
    _text(row["trace_id"], "trace_id", 160)
    if not isinstance(row["split"], str) or row["split"] not in {"train", "eval"}:
        raise ValueError("split must be train or eval")

    source = row["source"]
    if not isinstance(source, dict) or set(source) != {"kind", "source_group_id", "record_id", "created_at", "review_status"}:
        raise ValueError("invalid source provenance")
    if (not isinstance(source["kind"], str) or source["kind"] not in SOURCE_KINDS\n            or not isinstance(source["review_status"], str) or source["review_status"] not in REVIEW):
        raise ValueError("invalid source kind or review status")
    for key, limit in (("source_group_id", 160), ("record_id", 200), ("created_at", 40)):
        _text(source[key], f"source.{key}", limit)

    scenario = row["scenario"]
    if not isinstance(scenario, dict) or set(scenario) != {"family", "scenario_id", "description"}:
        raise ValueError("invalid scenario")
    for key, limit in (("family", 120), ("scenario_id", 160), ("description", 800)):
        _text(scenario[key], f"scenario.{key}", limit)

    state = row["state"]
    if not isinstance(state, dict) or set(state) != {"snapshot_id", "observed_at", "freshness_ms", "payload"}:
        raise ValueError("invalid state snapshot")
    _text(state["snapshot_id"], "state.snapshot_id", 160)
    _text(state["observed_at"], "state.observed_at", 40)
    freshness = state["freshness_ms"]
    if freshness is not None and (isinstance(freshness, bool) or not isinstance(freshness, int) or freshness < 0):
        raise ValueError("state.freshness_ms must be a non-negative integer or null")
    if not isinstance(state["payload"], dict):
        raise ValueError("state.payload must be an object")
    _text(row["action_catalog_version"], "action_catalog_version", 80)

    decision = row["decision"]
    if not isinstance(decision, dict) or set(decision) != {"proposal", "expected_outcome"}:
        raise ValueError("invalid decision")
    proposal = decision["proposal"]
    if not isinstance(proposal, dict):
        raise ValueError("decision.proposal must be an object")
    validated = validate_agent_decision(json.dumps(proposal, ensure_ascii=False, allow_nan=False))
    if validated["state_snapshot_id"] != state["snapshot_id"]:
        raise ValueError("decision snapshot does not match trace state")
    if validated["action_catalog_version"] != row["action_catalog_version"]:
        raise ValueError("decision action catalog does not match trace")
    _text(decision["expected_outcome"], "decision.expected_outcome", 500)

    supervisor = row["supervisor"]
    if not isinstance(supervisor, dict) or set(supervisor) != {"status", "reason_code", "checked_snapshot_id", "checked_catalog_version"}:
        raise ValueError("invalid supervisor record")
    if not isinstance(supervisor["status"], str) or supervisor["status"] not in {"approved", "blocked", "not_applicable"}:
        raise ValueError("invalid supervisor status")
    _text(supervisor["reason_code"], "supervisor.reason_code", 120)
    _text(supervisor["checked_snapshot_id"], "supervisor.checked_snapshot_id", 160)
    _text(supervisor["checked_catalog_version"], "supervisor.checked_catalog_version", 80)
    if supervisor["checked_snapshot_id"] != state["snapshot_id"] or supervisor["checked_catalog_version"] != row["action_catalog_version"]:
        raise ValueError("supervisor checks must bind to trace snapshot and catalog")

    executor = row["executor"]
    if not isinstance(executor, dict) or set(executor) != {"status", "result_id", "measured_observations"}:
        raise ValueError("invalid executor record")
    if not isinstance(executor["status"], str) or executor["status"] not in {"succeeded", "failed", "not_executed"}:
        raise ValueError("invalid executor status")
    if executor["status"] == "not_executed" and executor["result_id"] is not None:
        raise ValueError("not_executed cannot have result_id")
    if executor["status"] != "not_executed":
        _text(executor["result_id"], "executor.result_id", 200)
    observations = executor["measured_observations"]
    if not isinstance(observations, list) or len(observations) > 64:
        raise ValueError("measured_observations must be a list of at most 64 items")
    for item in observations:
        if not isinstance(item, dict) or set(item) != {"metric", "value", "unit", "observed_at"}:
            raise ValueError("invalid measured observation")
        _text(item["metric"], "observation.metric", 120)
        _text(item["observed_at"], "observation.observed_at", 40)
        if not isinstance(item["unit"], str) or len(item["unit"]) > 40:
            raise ValueError("observation.unit must be text <= 40 chars")
        value = item["value"]
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("observation value must be finite")

    outcome = row["outcome"]
    if not isinstance(outcome, dict) or set(outcome) != {"status", "verification_method", "verified", "summary"}:
        raise ValueError("invalid outcome")
    if not isinstance(outcome["status"], str) or outcome["status"] not in STATUSES or not isinstance(outcome["verified"], bool):
        raise ValueError("invalid outcome status or verified flag")
    _text(outcome["verification_method"], "outcome.verification_method", 120)
    _text(outcome["summary"], "outcome.summary", 600)

    if source["kind"] == "synthetic":
        if executor["status"] != "not_executed" or observations:
            raise ValueError("synthetic traces cannot claim execution or measured observations")
        if outcome["verified"] or outcome["status"] not in {"unknown", "blocked"}:
            raise ValueError("synthetic traces cannot claim verified real-world outcomes")
        if source["review_status"] == "independently_reviewed":
            raise ValueError("synthetic trace cannot claim independent review by default")
    if supervisor["status"] == "blocked" and executor["status"] != "not_executed":
        raise ValueError("blocked proposals must not be executed")
    if supervisor["status"] != "approved" and executor["status"] != "not_executed":
        raise ValueError("only approved proposals may have executor results")
    if validated["decision"]["mode"] != "act" and executor["status"] != "not_executed":
        raise ValueError("observe/wait/stop decisions cannot have executor results")
    if executor["status"] == "succeeded" and outcome["status"] == "failure":
        # A failed goal can follow a successful low-level action, but it must be explicitly described.
        if len(outcome["summary"].strip()) < 12:
            raise ValueError("failure after successful execution needs an explanatory summary")
    return row


def validate_dataset(path, expected_split):
    rows = []
    seen = set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = strict_json_loads(line)
            validate_trace(row)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
        if row["split"] != expected_split:
            raise ValueError(f"{path}:{line_no}: split label does not match {expected_split}")
        if row["trace_id"] in seen:
            raise ValueError(f"{path}:{line_no}: duplicate trace_id")
        seen.add(row["trace_id"])
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: dataset is empty")
    return rows


def validate_split_manifest(train_rows, eval_rows, manifest):
    required = {"version", "train_sha256", "eval_sha256", "train_source_groups", "eval_source_groups",
                "train_scenario_families", "eval_scenario_families", "quality_claim_eligible"}
    if not isinstance(manifest, dict) or set(manifest) != required:
        raise ValueError("split manifest fields do not match agent-trace-split.v1")
    if manifest["version"] != "agent-trace-split.v1" or manifest["quality_claim_eligible"] is not False:
        raise ValueError("manifest version invalid or quality claims must remain disabled")
    train_groups = {r["source"]["source_group_id"] for r in train_rows}
    eval_groups = {r["source"]["source_group_id"] for r in eval_rows}
    train_families = {r["scenario"]["family"] for r in train_rows}
    eval_families = {r["scenario"]["family"] for r in eval_rows}
    if train_groups & eval_groups:
        raise ValueError("source group leakage between train and eval")
    if train_families & eval_families:
        raise ValueError("scenario family leakage between train and eval")
    if set(manifest["train_source_groups"]) != train_groups or set(manifest["eval_source_groups"]) != eval_groups:
        raise ValueError("manifest source group inventory mismatch")
    if set(manifest["train_scenario_families"]) != train_families or set(manifest["eval_scenario_families"]) != eval_families:
        raise ValueError("manifest scenario family inventory mismatch")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--eval", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    train_path, eval_path = Path(args.train), Path(args.eval)
    train_rows = validate_dataset(train_path, "train")
    eval_rows = validate_dataset(eval_path, "eval")
    manifest = strict_json_loads(Path(args.manifest).read_text(encoding="utf-8"))
    validate_split_manifest(train_rows, eval_rows, manifest)
    result = {
        "train_examples": len(train_rows), "eval_examples": len(eval_rows),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "eval_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        "quality_claim_eligible": False,
    }
    if result["train_sha256"] != manifest["train_sha256"] or result["eval_sha256"] != manifest["eval_sha256"]:
        raise SystemExit("dataset SHA-256 does not match frozen manifest")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
