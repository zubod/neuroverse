"""Sanitize historical NEURO CORE diagnostic exports into audit-only evidence.

This utility never emits device identifiers, app URLs, user agents, storage keys,
task titles, free-form log details, node IDs, or raw signal target lists. The
result is explicitly pending review and is not an N1 training dataset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path


SCHEMA = "neuro.core.historical_runtime_audit.v1"
SUPPORTED_REPORT_VERSIONS = {1, 9, 10}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def _finite_number(value, field, optional=False):
    if value is None and optional:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _timestamp(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("generatedAt must be a timezone-aware ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("generatedAt must be a timezone-aware ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("generatedAt must be a timezone-aware ISO-8601 timestamp")
    return parsed.isoformat()


def parse_report(path):
    path = Path(path)
    raw_bytes = path.read_bytes()
    raw = raw_bytes.decode("utf-8-sig")
    start = raw.find("{")
    if start < 0:
        raise ValueError(f"{path}: JSON report object not found")
    try:
        report = json.loads(
            raw[start:],
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"{path}: invalid diagnostic JSON: {exc}") from exc
    if not isinstance(report, dict):
        raise ValueError(f"{path}: report must be an object")

    version = report.get("reportVersion")
    if type(version) is not int or version not in SUPPORTED_REPORT_VERSIONS:
        raise ValueError(f"{path}: unsupported reportVersion")
    generated_at = _timestamp(report.get("generatedAt"))
    memory = report.get("memory")
    if not isinstance(memory, dict):
        raise ValueError(f"{path}: memory object is required")

    signals = memory.get("signalHistory", [])
    logs = memory.get("recentLog", [])
    tasks = memory.get("tasks", [])
    traces = memory.get("n1DecisionTrace", [])
    if not isinstance(signals, list) or not isinstance(logs, list) or not isinstance(tasks, list):
        raise ValueError(f"{path}: signalHistory, recentLog, and tasks must be arrays")
    if not isinstance(traces, list):
        raise ValueError(f"{path}: n1DecisionTrace must be an array")

    intensities = []
    deltas = []
    target_sets = set()
    accepted = 0
    for index, signal in enumerate(signals):
        if not isinstance(signal, dict):
            raise ValueError(f"{path}: signalHistory[{index}] must be an object")
        intensity = _finite_number(signal.get("intensity"), f"signalHistory[{index}].intensity")
        delta = _finite_number(signal.get("activityDelta"), f"signalHistory[{index}].activityDelta")
        targets = signal.get("targets")
        if not isinstance(targets, list) or any(type(target) is not int for target in targets):
            raise ValueError(f"{path}: signalHistory[{index}].targets must be integer indices")
        intensities.append(intensity)
        deltas.append(delta)
        target_sets.add(tuple(targets))
        model_accepted = signal.get("modelAccepted")
        if model_accepted is not None and type(model_accepted) is not bool:
            raise ValueError(f"{path}: signalHistory[{index}].modelAccepted must be boolean")
        if model_accepted is True:
            accepted += 1

    duplicate_task_skips = 0
    for index, item in enumerate(logs):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: recentLog[{index}] must be an object")
        title = item.get("title", "")
        if not isinstance(title, str):
            raise ValueError(f"{path}: recentLog[{index}].title must be text")
        if title == "Повтор или общая задача пропущена":
            duplicate_task_skips += 1

    cycles = memory.get("cycles")
    if type(cycles) is not int or cycles < 0:
        raise ValueError(f"{path}: memory.cycles must be a non-negative integer")
    artifact_count = memory.get("artifactCount")
    if artifact_count is not None and (type(artifact_count) is not int or artifact_count < 0):
        raise ValueError(f"{path}: memory.artifactCount must be a non-negative integer")

    self_model = report.get("selfModel", {})
    runtime = report.get("runtime", {})
    network = report.get("network", {})
    if not isinstance(self_model, dict) or not isinstance(runtime, dict) or not isinstance(network, dict):
        raise ValueError(f"{path}: selfModel, runtime, and network must be objects")

    success_rate = _finite_number(
        self_model.get("successRate"), "selfModel.successRate", optional=True
    )
    if success_rate is not None and not 0 <= success_rate <= 1:
        raise ValueError(f"{path}: selfModel.successRate must be in [0, 1]")
    last_outcome = self_model.get("lastOutcome")
    if last_outcome is not None and (
        not isinstance(last_outcome, str)
        or last_outcome not in {"success", "partial", "failure", "none", "unknown"}
    ):
        raise ValueError(f"{path}: selfModel.lastOutcome is not a recognized status")
    for field in ("enginePresent", "modelRecoveryRequired"):
        value = runtime.get(field)
        if value is not None and type(value) is not bool:
            raise ValueError(f"{path}: runtime.{field} must be boolean")
    active_nodes = network.get("activeNodes")
    if active_nodes is not None and (type(active_nodes) is not int or active_nodes < 0):
        raise ValueError(f"{path}: network.activeNodes must be a non-negative integer")

    trace_pending = sum(
        1 for trace in traces
        if isinstance(trace, dict)
        and trace.get("review_status") == "pending_review"
        and trace.get("synthetic") is False
    )
    trace_completed = sum(
        1 for trace in traces
        if isinstance(trace, dict) and isinstance(trace.get("finishedAt"), str)
    )
    trace_incomplete = len(traces) - trace_completed
    mean_delta = sum(deltas) / len(deltas) if deltas else None
    record = {
        "schema": SCHEMA,
        "source_type": "observed_telemetry",
        "source_reference": f"NEURO CORE diagnostic export reportVersion {version} sha256:{hashlib.sha256(raw_bytes).hexdigest()}",
        "source_report_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "report_version": version,
        "generated_at": generated_at,
        "cycles": cycles,
        "signal_count": len(signals),
        "signal_model_accepted_count": accepted,
        "n1_trace_count": len(traces),
        "n1_trace_pending_review_count": trace_pending,
        "n1_trace_completed_count": trace_completed,
        "n1_trace_incomplete_count": trace_incomplete,
        "signal_intensity_min": min(intensities) if intensities else None,
        "signal_intensity_max": max(intensities) if intensities else None,
        "mean_signal_activity_delta": mean_delta,
        "distinct_signal_target_sets": len(target_sets),
        "duplicate_task_skips_in_recent_log": duplicate_task_skips,
        "task_count_in_report": len(tasks),
        "artifact_count_in_report": artifact_count,
        "self_model_success_rate": success_rate,
        "self_model_last_outcome": last_outcome,
        "network_mean_activity_at_report": _finite_number(
            network.get("meanActivity"), "network.meanActivity", optional=True
        ),
        "network_active_nodes_at_report": network.get("activeNodes"),
        "runtime_engine_present_at_report": runtime.get("enginePresent"),
        "runtime_recovery_required_at_report": runtime.get("modelRecoveryRequired"),
        "review_status": "pending_review",
        "synthetic": False,
        "training_eligible": False,
        "limitations": [
            "no row-level human review record",
            "not an independent sample from other users or devices",
            "executed action history does not prove the pre-action task choice was correct",
            "self-reported success and modelAccepted are not independent outcome verification",
        ],
    }
    canonical = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    record["source_fingerprint"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return record


def audit_reports(paths):
    records = []
    seen = set()
    for path in paths:
        record = parse_report(path)
        fingerprint = record["source_fingerprint"]
        if fingerprint not in seen:
            seen.add(fingerprint)
            records.append(record)
    if not records:
        raise ValueError("no diagnostic reports supplied")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", help="Diagnostic report text/JSON files")
    parser.add_argument("--output", required=True, help="Sanitized audit-only JSONL output")
    args = parser.parse_args()
    records = audit_reports(args.reports)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records),
        encoding="utf-8",
    )
    print(json.dumps({"records": len(records), "deduplicated": True, "training_eligible": False}, indent=2))


if __name__ == "__main__":
    main()
