#!/usr/bin/env python3
"""Verify a NEURO CORE N1 independent held-out evaluation ZIP.

The validator checks provenance, artifact integrity, row-level human review,
class/group coverage, and the declared release-evaluation gate. It never
trains, evaluates, or promotes a model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import stat
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from sft_eval_data import load_eval_rows
from validate_data import TASKS, strict_json_loads

BUNDLE_SCHEMA = "neuro.core.n1_human_eval_bundle.v1"
MAX_FILE_BYTES = 50 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024
HEX_256 = re.compile(r"^[0-9a-f]{64}$")


def _read_zip(path: Path):
    if not path.is_file() or not zipfile.is_zipfile(path):
        raise ValueError("input must be an evaluation review ZIP file")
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
            if len(parts) != 1:
                raise ValueError(f"unexpected nested ZIP path: {name}")
            if name in files:
                raise ValueError(f"duplicate ZIP entry: {name}")
            if info.file_size > MAX_FILE_BYTES:
                raise ValueError(f"bundle entry too large: {name}")
            total += info.file_size
            if total > MAX_TOTAL_BYTES:
                raise ValueError("bundle exceeds total size limit")
            if name in {"review_manifest.json", "eval_reviewed.jsonl", "excluded.jsonl", "skipped.jsonl"}:
                files[name] = archive.read(info)
    required = {"review_manifest.json", "eval_reviewed.jsonl"}
    missing = required - set(files)
    if missing:
        raise ValueError(f"bundle is missing required files: {sorted(missing)}")
    return files


def _json(raw: bytes, label: str):
    try:
        return strict_json_loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON") from exc


def _jsonl(raw: bytes, label: str):
    rows = []
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8") from exc
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            raise ValueError(f"{label}:{line_no}: blank lines are not allowed")
        rows.append(_json(line.encode("utf-8"), f"{label}:{line_no}"))
    return rows


def validate_eval_review_bundle(path: Path):
    files = _read_zip(path)
    manifest = _json(files["review_manifest.json"], "review_manifest.json")
    if not isinstance(manifest, dict) or manifest.get("schema") != BUNDLE_SCHEMA:
        raise ValueError("unsupported evaluation bundle manifest schema")
    reports = manifest.get("source_reports")
    if not isinstance(reports, list) or not reports:
        raise ValueError("manifest must contain at least one source report")
    report_hashes = set()
    source_candidate_count = 0
    for report in reports:
        if not isinstance(report, dict) or report.get("report_version") != 10:
            raise ValueError("only reportVersion 10 source reports are supported")
        digest = report.get("sha256")
        if not isinstance(digest, str) or not HEX_256.fullmatch(digest) or digest in report_hashes:
            raise ValueError("source report hashes must be unique SHA-256 values")
        report_hashes.add(digest)
        count = report.get("candidate_count")
        if type(count) is not int or count < 0:
            raise ValueError("source report candidate_count must be a positive integer")
        source_candidate_count += count

    artifact = manifest.get("artifacts", {}).get("eval_reviewed.jsonl")
    if not isinstance(artifact, dict):
        raise ValueError("manifest lacks eval_reviewed.jsonl artifact metadata")
    raw_eval = files["eval_reviewed.jsonl"]
    digest = hashlib.sha256(raw_eval).hexdigest()
    if artifact.get("sha256") != digest:
        raise ValueError("eval_reviewed.jsonl SHA-256 does not match manifest")
    raw_rows = _jsonl(raw_eval, "eval_reviewed.jsonl")
    if type(artifact.get("rows")) is not int or artifact["rows"] != len(raw_rows):
        raise ValueError("eval_reviewed.jsonl row count does not match manifest")
    if len(raw_rows) > source_candidate_count:
        raise ValueError("evaluation row count exceeds source candidate count")

    reviewed_candidate_ids = set()
    for index, row in enumerate(raw_rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"eval_reviewed.jsonl:{index}: row must be an object")
        candidate_id = row.get("candidate_id")
        if not isinstance(candidate_id, str) or not HEX_256.fullmatch(candidate_id):
            raise ValueError(f"eval_reviewed.jsonl:{index}: candidate_id must be SHA-256")
        if candidate_id in reviewed_candidate_ids:
            raise ValueError(f"eval_reviewed.jsonl:{index}: duplicate candidate_id")
        reviewed_candidate_ids.add(candidate_id)
        reference = row.get("source_reference", "")
        if not isinstance(reference, str) or not any(f"sha256:{report_hash}" in reference for report_hash in report_hashes):
            raise ValueError(f"eval_reviewed.jsonl:{index}: source_reference is not bound to a manifest report")

    with tempfile.TemporaryDirectory() as tmp:
        eval_path = Path(tmp) / "eval_reviewed.jsonl"
        eval_path.write_bytes(raw_eval)
        rows, reviewed = load_eval_rows(eval_path)
    if reviewed is not True:
        raise ValueError("evaluation rows are not fully human-reviewed")

    counts = Counter(row["expected"] for row in rows)
    groups_by_task = defaultdict(set)
    all_groups = set()
    for row in rows:
        group = row["source_group_id"]
        all_groups.add(group)
        groups_by_task[row["expected"]].add(group)
    task_counts = {task: counts.get(task, 0) for task in sorted(TASKS)}
    groups_per_task = {task: len(groups_by_task[task]) for task in sorted(TASKS)}

    aliases = {row["review"]["reviewer"] for row in raw_rows}
    review = manifest.get("review")
    if not isinstance(review, dict):
        raise ValueError("manifest lacks review summary")
    if review.get("reviewed_examples") != len(rows):
        raise ValueError("manifest reviewed_examples does not match data")
    if review.get("task_counts") != task_counts:
        raise ValueError("manifest task_counts does not match data")
    if review.get("source_groups_total") != len(all_groups):
        raise ValueError("manifest source_groups_total does not match data")
    if review.get("source_groups_per_task") != groups_per_task:
        raise ValueError("manifest source_groups_per_task does not match data")
    if set(review.get("reviewer_aliases", [])) != aliases:
        raise ValueError("manifest reviewer aliases do not match row audit records")

    excluded = _jsonl(files["excluded.jsonl"], "excluded.jsonl") if "excluded.jsonl" in files else []
    skipped = _jsonl(files["skipped.jsonl"], "skipped.jsonl") if "skipped.jsonl" in files else []
    excluded_ids = set()
    for row in excluded:
        if (not isinstance(row, dict) or not isinstance(row.get("candidate_id"), str)
                or not HEX_256.fullmatch(row["candidate_id"]) or len(row.get("reason", "")) < 15):
            raise ValueError("excluded row lacks a valid candidate_id or meaningful reason")
        if row["candidate_id"] in reviewed_candidate_ids or row["candidate_id"] in excluded_ids:
            raise ValueError("duplicate candidate_id across reviewed/excluded decisions")
        excluded_ids.add(row["candidate_id"])
    skipped_ids = set()
    for candidate_id in skipped:
        if not isinstance(candidate_id, str) or not HEX_256.fullmatch(candidate_id):
            raise ValueError("skipped entry must be a SHA-256 candidate_id")
        if candidate_id in skipped_ids or candidate_id in excluded_ids or candidate_id in reviewed_candidate_ids:
            raise ValueError("duplicate candidate_id across review decisions")
        skipped_ids.add(candidate_id)
    if review.get("excluded_examples") != len(excluded):
        raise ValueError("manifest excluded_examples does not match data")
    if review.get("skipped_examples") != len(skipped):
        raise ValueError("manifest skipped_examples does not match data")
    if len(rows) + len(excluded) + len(skipped) > source_candidate_count:
        raise ValueError("review decisions exceed source candidate count")

    gate = (
        len(rows) >= 200
        and all(counts.get(task, 0) >= 10 for task in TASKS)
        and len(all_groups) >= 10
        and all(len(groups_by_task[task]) >= 2 for task in TASKS)
    )
    if review.get("minimum_release_eval_gate_passed") is not gate:
        raise ValueError("manifest evaluation gate flag does not match verified data")
    return {
        "valid": True,
        "reviewed_examples": len(rows),
        "task_counts": task_counts,
        "source_reports": len(reports),
        "source_groups_total": len(all_groups),
        "source_groups_per_task": groups_per_task,
        "reviewer_aliases": sorted(aliases),
        "excluded_examples": len(excluded),
        "skipped_examples": len(skipped),
        "evaluation_dataset_sha256": digest,
        "minimum_release_eval_gate_passed": gate,
        "training_performed": False,
        "model_evaluated": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", help="Held-out evaluation review ZIP")
    parser.add_argument("--require-release-gate", action="store_true",
                        help="Return failure unless 200-case release evaluation coverage is met")
    args = parser.parse_args()
    try:
        report = validate_eval_review_bundle(Path(args.bundle))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SystemExit(f"EVAL_REVIEW_BUNDLE_REJECTED: {exc}") from exc
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.require_release_gate and not report["minimum_release_eval_gate_passed"]:
        raise SystemExit("EVAL_REVIEW_BUNDLE_VALID_BUT_BELOW_RELEASE_GATE")


if __name__ == "__main__":
    main()
