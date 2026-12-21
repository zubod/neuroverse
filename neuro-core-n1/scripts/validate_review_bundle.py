#!/usr/bin/env python3
"""Verify a NEURO CORE N1 human-review ZIP before any training is considered.

This tool validates the review manifest, source binding, artifact checksum,
row-level human audit records, task coverage, and session-group coverage.
It never trains a model or upgrades a row to reviewed.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import stat
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from classifier_data import reject_unreviewed_training_row
from classifier_prompt import SYSTEM_PROMPT
from validate_data import TASKS, strict_json_loads, validate_output

BUNDLE_SCHEMA = "neuro.core.n1_human_review_bundle.v1"
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024
HEX_256 = re.compile(r"^[0-9a-f]{64}$")


def _json_bytes(raw: bytes, label: str):
    try:
        return strict_json_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON") from exc


def _read_bundle(path: Path):
    if path.is_dir():
        files = {}
        total = 0
        for name in ("review_manifest.json", "train_reviewed.jsonl", "excluded.jsonl", "skipped.jsonl"):
            item = path / name
            if item.exists():
                if not item.is_file() or item.is_symlink():
                    raise ValueError(f"unsafe bundle entry: {name}")
                size = item.stat().st_size
                if size > MAX_FILE_BYTES:
                    raise ValueError(f"bundle entry too large: {name}")
                total += size
                files[name] = item.read_bytes()
        if total > MAX_TOTAL_BYTES:
            raise ValueError("bundle exceeds total size limit")
        return files

    if not path.is_file():
        raise ValueError(f"bundle does not exist: {path}")
    if not zipfile.is_zipfile(path):
        raise ValueError("input must be a review bundle ZIP or extracted bundle directory")
    files = {}
    total = 0
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            name = info.filename
            parts = Path(name).parts
            mode = info.external_attr >> 16
            if (not name or name.startswith("/") or "\\\\" in name
                    or ".." in parts or stat.S_ISLNK(mode) or info.is_dir()):
                raise ValueError(f"unsafe ZIP entry: {name!r}")
            if name in files:
                raise ValueError(f"duplicate ZIP entry: {name}")
            if len(parts) != 1:
                raise ValueError(f"unexpected nested ZIP path: {name}")
            if info.file_size > MAX_FILE_BYTES:
                raise ValueError(f"bundle entry too large: {name}")
            total += info.file_size
            if total > MAX_TOTAL_BYTES:
                raise ValueError("bundle exceeds total size limit")
            if name in {"review_manifest.json", "train_reviewed.jsonl", "excluded.jsonl", "skipped.jsonl"}:
                files[name] = archive.read(info)
    return files


def _read_jsonl(raw: bytes, label: str):
    rows = []
    for line_no, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"{label}:{line_no}: blank lines are not allowed")
        rows.append(_json_bytes(line.encode("utf-8"), f"{label}:{line_no}"))
    return rows


def validate_review_bundle(path: Path):
    files = _read_bundle(path)
    required = {"review_manifest.json", "train_reviewed.jsonl"}
    missing = required - set(files)
    if missing:
        raise ValueError(f"bundle is missing required files: {sorted(missing)}")

    manifest = _json_bytes(files["review_manifest.json"], "review_manifest.json")
    if not isinstance(manifest, dict) or manifest.get("schema") != BUNDLE_SCHEMA:
        raise ValueError("unsupported review bundle manifest schema")
    sources = manifest.get("source_reports")
    if not isinstance(sources, list) or not sources:
        raise ValueError("manifest must bind at least one source diagnostic report")
    source_hashes = set()
    candidate_count = 0
    for source in sources:
        if not isinstance(source, dict) or source.get("report_version") != 10:
            raise ValueError("only diagnostic reportVersion 10 is supported")
        source_hash = source.get("sha256")
        if not isinstance(source_hash, str) or not HEX_256.fullmatch(source_hash) or source_hash in source_hashes:
            raise ValueError("source report hashes must be unique SHA-256 values")
        source_hashes.add(source_hash)
        count = source.get("candidate_count")
        if type(count) is not int or count < 0:
            raise ValueError("source report candidate_count must be a non-negative integer")
        candidate_count += count

        artifact = manifest.get("artifacts", {}).get("train_reviewed.jsonl")
    if not isinstance(artifact, dict):
        raise ValueError("manifest lacks train_reviewed.jsonl artifact metadata")
    raw_train = files["train_reviewed.jsonl"]
    digest = hashlib.sha256(raw_train).hexdigest()
    if artifact.get("sha256") != digest:
        raise ValueError("train_reviewed.jsonl SHA-256 does not match manifest")
    rows = _read_jsonl(raw_train, "train_reviewed.jsonl")
    if type(artifact.get("rows")) is not int or artifact["rows"] != len(rows):
        raise ValueError("train_reviewed.jsonl row count does not match manifest")
    if len(rows) > candidate_count:
        raise ValueError("reviewed row count exceeds source candidate count")

    aliases = set()
    counts = Counter()
    groups_by_task = defaultdict(set)
    candidate_ids = set()
    traces = set()
    for index, row in enumerate(rows, 1):
        label = f"train_reviewed.jsonl:{index}"
        if not isinstance(row, dict) or row.get("schema") != "neuro.core.n1_training_row.v1":
            raise ValueError(f"{label}: unsupported training row schema")
        reject_unreviewed_training_row(row)
        if row.get("source_type") != "observed_telemetry":
            raise ValueError(f"{label}: only observed telemetry is accepted here")
        for field in ("candidate_id", "source_group_id", "source_trace_id"):
            if not isinstance(row.get(field), str) or not HEX_256.fullmatch(row[field]):
                raise ValueError(f"{label}: {field} must be a SHA-256 hex identifier")
        if row["candidate_id"] in candidate_ids:
            raise ValueError(f"{label}: duplicate candidate_id")
        candidate_ids.add(row["candidate_id"])
        trace_key = (row["source_group_id"], row["source_trace_id"])
        if trace_key in traces:
            raise ValueError(f"{label}: duplicate source trace within source group")
        traces.add(trace_key)
        if type(row.get("cycle")) is not int or row["cycle"] < 0:
            raise ValueError(f"{label}: cycle must be a non-negative integer")
        reference = row.get("source_reference", "")
        if not isinstance(reference, str) or not any(f"sha256:{source_hash}" in reference for source_hash in source_hashes):
            raise ValueError(f"{label}: source_reference does not bind to manifest report hash")

        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError(f"{label}: expected exactly three chat messages")
        if [m.get("role") if isinstance(m, dict) else None for m in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"{label}: expected system/user/assistant message order")
        if messages[0].get("content") != SYSTEM_PROMPT:
            raise ValueError(f"{label}: unexpected canonical system prompt")
        if not isinstance(messages[1].get("content"), str) or not messages[1]["content"].startswith("Телеметрия NEURO CORE:\n"):
            raise ValueError(f"{label}: user message is not a telemetry snapshot")
        assistant = messages[2].get("content")
        validate_output(assistant)
        target = json.loads(assistant)
        if target.get("task") != row.get("task") or row.get("task") not in TASKS:
            raise ValueError(f"{label}: task label does not match validated assistant target")
        if len(target.get("reason", "")) < 15 or len(target.get("hypothesis", "")) < 15:
            raise ValueError(f"{label}: reviewed reason/hypothesis are too short")
        review = row["review"]
        if len(review["rationale"]) < 30:
            raise ValueError(f"{label}: human review rationale is too short")
        aliases.add(review["reviewer"])
        counts[row["task"]] += 1
        groups_by_task[row["task"]].add(row["source_group_id"])

    review_meta = manifest.get("review")
    if not isinstance(review_meta, dict):
        raise ValueError("manifest lacks review summary")
    actual_counts = {task: counts.get(task, 0) for task in sorted(TASKS)}
    actual_groups = {task: len(groups_by_task[task]) for task in sorted(TASKS)}
    if review_meta.get("reviewed_examples") != len(rows):
        raise ValueError("manifest reviewed_examples does not match data")
    if review_meta.get("task_counts") != actual_counts:
        raise ValueError("manifest task_counts does not match data")
    if review_meta.get("source_groups_per_task") != actual_groups:
        raise ValueError("manifest source_groups_per_task does not match data")
    if set(review_meta.get("reviewer_aliases", [])) != aliases:
        raise ValueError("manifest reviewer aliases do not match row audit records")

    excluded = _read_jsonl(files["excluded.jsonl"], "excluded.jsonl") if "excluded.jsonl" in files else []
    skipped = _read_jsonl(files["skipped.jsonl"], "skipped.jsonl") if "skipped.jsonl" in files else []
    if len(rows) + len(excluded) + len(skipped) > candidate_count:
        raise ValueError("review decisions exceed source candidate count")
    excluded_ids = set()
    for item in excluded:
        if (not isinstance(item, dict)
                or not isinstance(item.get("candidate_id"), str)
                or not HEX_256.fullmatch(item["candidate_id"])
                or len(item.get("reason", "")) < 15):
            raise ValueError("excluded row lacks a valid candidate_id or meaningful exclusion reason")
        if item["candidate_id"] in candidate_ids or item["candidate_id"] in excluded_ids:
            raise ValueError("duplicate candidate_id across reviewed/excluded decisions")
        excluded_ids.add(item["candidate_id"])
    skipped_ids = set()
    for candidate_id in skipped:
        if not isinstance(candidate_id, str) or not HEX_256.fullmatch(candidate_id):
            raise ValueError("skipped entry must be a SHA-256 candidate_id")
        if candidate_id in candidate_ids or candidate_id in excluded_ids or candidate_id in skipped_ids:
            raise ValueError("duplicate candidate_id across review decisions")
        skipped_ids.add(candidate_id)
    if review_meta.get("excluded_examples") != len(excluded):
        raise ValueError("manifest excluded_examples does not match data")
    if review_meta.get("skipped_examples") != len(skipped):
        raise ValueError("manifest skipped_examples does not match data")

    gate = (
        len(rows) >= 40
        and all(counts.get(task, 0) >= 3 for task in TASKS)
        and all(len(groups_by_task[task]) >= 3 for task in TASKS)
    )
    if review_meta.get("initial_training_gate_passed") is not gate:
        raise ValueError("manifest initial training gate flag does not match verified data")
    return {
        "valid": True,
        "reviewed_examples": len(rows),
        "task_counts": actual_counts,
        "source_groups_per_task": actual_groups,
        "reviewer_aliases": sorted(aliases),
        "excluded_examples": len(excluded),
        "skipped_examples": len(skipped),
        "source_report_sha256s": sorted(source_hashes),
        "training_dataset_sha256": digest,
        "eligible_for_initial_research_training": gate,
        "training_performed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="Review bundle ZIP or extracted directory")
    parser.add_argument("--require-training-gate", action="store_true",
                        help="Return failure unless minimum reviewed coverage is met")
    args = parser.parse_args()
    try:
        report = validate_review_bundle(Path(args.bundle))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"REVIEW_BUNDLE_REJECTED: {exc}") from exc
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.require_training_gate and not report["eligible_for_initial_research_training"]:
        raise SystemExit("REVIEW_BUNDLE_VALID_BUT_BELOW_INITIAL_TRAINING_GATE")


if __name__ == "__main__":
    main()
