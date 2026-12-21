"""Extract privacy-safe, pending-review N1 candidates from reportVersion 10 exports.

Only structured telemetry snapshots and enum/numeric outcomes are retained.
Device metadata, URLs, free-form goals, task titles, raw logs, and worker/user
identifiers are intentionally excluded. The output is never training-eligible
until a real human assigns and records a CORE task label.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def _timestamp(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a timezone-aware ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} must be a timezone-aware ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must be a timezone-aware ISO-8601 timestamp")
    return parsed.isoformat()


def _number(value, field, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    if minimum is not None and number < minimum:
        raise ValueError(f"{field} is below its minimum")
    if maximum is not None and number > maximum:
        raise ValueError(f"{field} is above its maximum")
    return number


def _integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def validate_context(context, field):
    if not isinstance(context, dict):
        raise ValueError(f"{field} must be an object")
    required = {"goalClass", "network", "runtime", "selfModel", "taskQueue", "ecosystem", "recentSignals"}
    if not required.issubset(context):
        raise ValueError(f"{field} is missing required context groups")
    if context["goalClass"] not in {"low_activity", "few_active_nodes", "high_activity", "general_telemetry_review"}:
        raise ValueError(f"{field}.goalClass is invalid")

    network = context["network"]
    if not isinstance(network, dict):
        raise ValueError(f"{field}.network must be an object")
    node_count = _integer(network.get("nodeCount"), f"{field}.network.nodeCount", 1)
    if node_count > 256:
        raise ValueError(f"{field}.network.nodeCount exceeds the supported bound")
    _integer(network.get("edgeCount"), f"{field}.network.edgeCount")
    mean_activity = _number(network.get("meanActivity"), f"{field}.network.meanActivity", 0, 1)
    variance = _number(network.get("variance"), f"{field}.network.variance", 0, 1)
    active_nodes = _integer(network.get("activeNodes"), f"{field}.network.activeNodes")
    if active_nodes > node_count:
        raise ValueError(f"{field}.network.activeNodes exceeds nodeCount")
    min_activity = _number(network.get("minActivity"), f"{field}.network.minActivity", 0, 1)
    max_activity = _number(network.get("maxActivity"), f"{field}.network.maxActivity", 0, 1)
    if min_activity > max_activity or not min_activity <= mean_activity <= max_activity:
        raise ValueError(f"{field}.network activity bounds are inconsistent")
    node_activity = network.get("nodeActivity")
    if not isinstance(node_activity, list) or len(node_activity) != node_count:
        raise ValueError(f"{field}.network.nodeActivity length must equal nodeCount")
    values = [_number(value, f"{field}.network.nodeActivity[{index}]", 0, 1)
              for index, value in enumerate(node_activity)]
    measured_mean = sum(values) / len(values)
    measured_variance = sum((value - measured_mean) ** 2 for value in values) / len(values)
    if abs(measured_mean - mean_activity) > 0.0001 or abs(measured_variance - variance) > 0.0001:
        raise ValueError(f"{field}.network summary does not match nodeActivity")
    if sum(value >= 0.1 for value in values) != active_nodes:
        raise ValueError(f"{field}.network.activeNodes does not match nodeActivity")

    runtime = context["runtime"]
    if not isinstance(runtime, dict) or not isinstance(runtime.get("inferenceBackend"), str):
        raise ValueError(f"{field}.runtime is invalid")
    for key in ("enginePresent", "cpuModelLoaded", "cpuModelLoading", "recoveryRequired",
                "gpuApiPresent", "gpuAdapterBlocked", "busy", "paused", "autonomous"):
        if type(runtime.get(key)) is not bool:
            raise ValueError(f"{field}.runtime.{key} must be boolean")

    self_model = context["selfModel"]
    if not isinstance(self_model, dict):
        raise ValueError(f"{field}.selfModel must be an object")
    _integer(self_model.get("observedCycles"), f"{field}.selfModel.observedCycles")
    _number(self_model.get("successRate"), f"{field}.selfModel.successRate", 0, 1)
    _integer(self_model.get("consecutiveFailures"), f"{field}.selfModel.consecutiveFailures")
    if not isinstance(self_model.get("lastOutcome"), str) or not isinstance(self_model.get("weakestCapability"), str):
        raise ValueError(f"{field}.selfModel status fields must be text")
    _number(self_model.get("weakestCapabilityScore"), f"{field}.selfModel.weakestCapabilityScore", 0, 1)
    capabilities = self_model.get("capabilities")
    if not isinstance(capabilities, dict):
        raise ValueError(f"{field}.selfModel.capabilities must be an object")
    for key, value in capabilities.items():
        if value is not None:
            _number(value, f"{field}.selfModel.capabilities.{key}", 0, 1)

    task_queue = context["taskQueue"]
    if not isinstance(task_queue, dict):
        raise ValueError(f"{field}.taskQueue must be an object")
    for key in ("planned", "running", "partial", "completed", "abandoned"):
        _integer(task_queue.get(key), f"{field}.taskQueue.{key}")

    ecosystem = context["ecosystem"]
    if not isinstance(ecosystem, dict):
        raise ValueError(f"{field}.ecosystem must be an object")
    for key in ("tick", "alive", "plants", "seeds"):
        _integer(ecosystem.get(key), f"{field}.ecosystem.{key}")
    for key in ("plantDistribution", "seedDistribution", "creatureDistribution"):
        values = ecosystem.get(key)
        if not isinstance(values, list) or len(values) != 16:
            raise ValueError(f"{field}.ecosystem.{key} must contain 16 cells")
        for index, value in enumerate(values):
            _integer(value, f"{field}.ecosystem.{key}[{index}]")
        expected_total = ecosystem[{"plantDistribution": "plants", "seedDistribution": "seeds",
                                   "creatureDistribution": "alive"}[key]]
        if sum(values) != expected_total:
            raise ValueError(f"{field}.ecosystem.{key} does not match its total count")

    recent_signals = context["recentSignals"]
    if not isinstance(recent_signals, list) or len(recent_signals) > 3:
        raise ValueError(f"{field}.recentSignals must contain at most three entries")
    for index, signal in enumerate(recent_signals):
        if not isinstance(signal, dict):
            raise ValueError(f"{field}.recentSignals[{index}] must be an object")
        _integer(signal.get("cycle"), f"{field}.recentSignals[{index}].cycle")
        _number(signal.get("intensity"), f"{field}.recentSignals[{index}].intensity", 0, 1)
        _number(signal.get("meanBefore"), f"{field}.recentSignals[{index}].meanBefore", 0, 1)
        _number(signal.get("meanActivity"), f"{field}.recentSignals[{index}].meanActivity", 0, 1)
        _number(signal.get("activityDelta"), f"{field}.recentSignals[{index}].activityDelta", -1, 1)
        _integer(signal.get("targetCount"), f"{field}.recentSignals[{index}].targetCount", 0)
        if signal["targetCount"] > node_count:
            raise ValueError(f"{field}.recentSignals[{index}].targetCount exceeds nodeCount")
        if type(signal.get("modelAccepted")) is not bool:
            raise ValueError(f"{field}.recentSignals[{index}].modelAccepted must be boolean")



def project_context(context):
    """Return only the validated, explicitly allow-listed telemetry fields."""
    network = context["network"]
    runtime = context["runtime"]
    self_model = context["selfModel"]
    task_queue = context["taskQueue"]
    ecosystem = context["ecosystem"]
    return {
        "goalClass": context["goalClass"],
        "network": {key: network[key] for key in (
            "nodeCount", "edgeCount", "meanActivity", "variance", "activeNodes",
            "minActivity", "maxActivity", "nodeActivity"
        )},
        "runtime": {key: runtime[key] for key in (
            "inferenceBackend", "enginePresent", "cpuModelLoaded", "cpuModelLoading",
            "recoveryRequired", "gpuApiPresent", "gpuAdapterBlocked", "busy",
            "paused", "autonomous"
        )},
        "selfModel": {
            key: self_model[key] for key in (
                "observedCycles", "successRate", "consecutiveFailures", "lastOutcome",
                "weakestCapability", "weakestCapabilityScore"
            )
        } | {"capabilities": {
            key: self_model["capabilities"][key]
            for key in ("planning", "codeValidation", "feedbackUse")
            if key in self_model["capabilities"]
        }},
        "taskQueue": {key: task_queue[key] for key in (
            "planned", "running", "partial", "completed", "abandoned"
        )},
        "ecosystem": {
            key: ecosystem[key] for key in (
                "tick", "alive", "plants", "seeds", "plantDistribution",
                "seedDistribution", "creatureDistribution"
            )
        },
        "recentSignals": [
            {key: signal[key] for key in (
                "cycle", "intensity", "meanBefore", "meanActivity", "activityDelta",
                "targetCount", "modelAccepted"
            )}
            for signal in context["recentSignals"]
        ],
    }


def project_selection(selection):
    return {key: selection.get(key) for key in (
        "source", "selectedTaskKind", "selectedTaskPriority", "selectedTaskStatus",
        "selectedTaskAttempts", "selectedTaskFailedAttempts"
    )}


def project_plan(plan):
    return {
        "taskCount": plan["taskCount"],
        "taskKinds": list(plan["taskKinds"]),
        "planningAccepted": plan["planningAccepted"],
        "noveltyVerified": plan["noveltyVerified"],
    }


def project_result(result):
    keys = (
        "outcome", "cycleCompleted", "modelUnavailable", "planningModelAccepted",
        "signalModelAccepted", "codeGenerationCompleted", "codeFallbackUsed",
        "feedbackMeasured", "feedbackUseful", "feedbackApplied",
        "taskExecutionVerified", "taskExecutionStatus", "failureClass"
    )
    return {key: result[key] for key in keys}


def project_signal(signal):
    if signal is None:
        return None
    return {key: signal[key] for key in (
        "intensity", "meanBefore", "meanActivity", "activityDelta",
        "targetCount", "modelAccepted"
    )}


def validate_trace(trace):
    if not isinstance(trace, dict):
        raise ValueError("trace must be an object")
    if trace.get("traceVersion") != 1:
        raise ValueError("unsupported traceVersion")
    operation_id = trace.get("operationId")
    if not isinstance(operation_id, str) or not operation_id or len(operation_id) > 100:
        raise ValueError("operationId is invalid")
    source_group_raw = trace.get("sourceGroupId")
    if not isinstance(source_group_raw, str) or not source_group_raw.strip() or len(source_group_raw) > 100:
        raise ValueError("sourceGroupId is invalid")
    cycle = _integer(trace.get("cycle"), "trace.cycle", 1)
    started_at = _timestamp(trace.get("startedAt"), "trace.startedAt")
    finished_at = _timestamp(trace.get("finishedAt"), "trace.finishedAt")
    if trace.get("source_type") != "observed_telemetry" or trace.get("synthetic") is not False:
        raise ValueError("trace provenance is invalid")
    if trace.get("review_status") != "pending_review" or trace.get("training_eligible") is not False:
        raise ValueError("trace must remain pending_review and training-ineligible")
    if trace.get("candidate_task") is not None:
        raise ValueError("candidate_task must remain unassigned before human review")

    validate_context(trace.get("decisionContext"), "trace.decisionContext")
    validate_context(trace.get("postOutcomeContext"), "trace.postOutcomeContext")

    selection = trace.get("selection")
    if not isinstance(selection, dict) or selection.get("source") not in {"saved_task", "telemetry_goal"}:
        raise ValueError("trace.selection is invalid")
    for key in ("selectedTaskAttempts", "selectedTaskFailedAttempts"):
        _integer(selection.get(key), f"trace.selection.{key}")
    for key in ("selectedTaskKind", "selectedTaskPriority", "selectedTaskStatus"):
        if selection.get(key) is not None and not isinstance(selection.get(key), str):
            raise ValueError(f"trace.selection.{key} must be text or null")

    plan = trace.get("plan")
    if not isinstance(plan, dict):
        raise ValueError("trace.plan must be a completed object")
    _integer(plan.get("taskCount"), "trace.plan.taskCount")
    if not isinstance(plan.get("taskKinds"), list) or any(not isinstance(x, str) for x in plan["taskKinds"]):
        raise ValueError("trace.plan.taskKinds must be a string array")
    for key in ("planningAccepted", "noveltyVerified"):
        if type(plan.get(key)) is not bool:
            raise ValueError(f"trace.plan.{key} must be boolean")

    result = trace.get("result")
    if not isinstance(result, dict) or result.get("outcome") not in {"success", "partial", "failed"}:
        raise ValueError("trace.result outcome is invalid")
    for key in ("cycleCompleted", "modelUnavailable", "planningModelAccepted", "signalModelAccepted",
                "codeGenerationCompleted", "codeFallbackUsed", "feedbackMeasured", "feedbackUseful",
                "feedbackApplied", "taskExecutionVerified"):
        if type(result.get(key)) is not bool:
            raise ValueError(f"trace.result.{key} must be boolean")
    if not isinstance(result.get("taskExecutionStatus"), str) or not isinstance(result.get("failureClass"), str):
        raise ValueError("trace.result status fields must be text")

    signal = trace.get("signal")
    if signal is not None:
        if not isinstance(signal, dict):
            raise ValueError("trace.signal must be an object or null")
        _number(signal.get("intensity"), "trace.signal.intensity", 0, 1)
        _number(signal.get("meanBefore"), "trace.signal.meanBefore", 0, 1)
        _number(signal.get("meanActivity"), "trace.signal.meanActivity", 0, 1)
        _number(signal.get("activityDelta"), "trace.signal.activityDelta", -1, 1)
        _integer(signal.get("targetCount"), "trace.signal.targetCount")
        if signal["targetCount"] > trace["decisionContext"]["network"]["nodeCount"]:
            raise ValueError("trace.signal.targetCount exceeds nodeCount")
        if type(signal.get("modelAccepted")) is not bool:
            raise ValueError("trace.signal.modelAccepted must be boolean")

    return {
        "operation_id": operation_id,
        "source_group_raw": source_group_raw,
        "cycle": cycle,
        "started_at": started_at,
        "finished_at": finished_at,
        "decision_context": project_context(trace["decisionContext"]),
        "selection": project_selection(selection),
        "plan": project_plan(plan),
        "result": project_result(result),
        "signal": project_signal(signal),
        "post_context": project_context(trace["postOutcomeContext"]),
    }


def extract_candidates(path):
    path = Path(path)
    raw_bytes = path.read_bytes()
    raw = raw_bytes.decode("utf-8-sig")
    start = raw.find("{")
    if start < 0:
        raise ValueError("diagnostic report JSON object not found")
    report = json.loads(raw[start:], object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(report, dict) or report.get("reportVersion") != 10:
        raise ValueError("a reportVersion 10 diagnostic export is required")
    generated_at = _timestamp(report.get("generatedAt"), "report.generatedAt")
    memory = report.get("memory")
    if not isinstance(memory, dict) or not isinstance(memory.get("n1DecisionTrace"), list):
        raise ValueError("report.memory.n1DecisionTrace must be an array")

    traces = memory["n1DecisionTrace"]
    if not traces:
        raise ValueError("report contains no N1 decision traces")
    source_report_id = hashlib.sha256(raw_bytes).hexdigest()
    rows = []
    seen = set()
    source_groups = set()
    incomplete_trace_count = 0
    for raw_trace in traces:
        if not isinstance(raw_trace, dict) or not raw_trace.get("finishedAt"):
            incomplete_trace_count += 1
            continue
        trace = validate_trace(raw_trace)
        if trace["operation_id"] in seen:
            raise ValueError(f"duplicate operationId in N1 trace: {trace['operation_id']}")
        seen.add(trace["operation_id"])
        source_group_id = hashlib.sha256(trace["source_group_raw"].encode("utf-8")).hexdigest()
        source_groups.add(source_group_id)
        candidate_id = hashlib.sha256(
            f"{source_group_id}|{trace['operation_id']}".encode("utf-8")
        ).hexdigest()
        rows.append({
            "schema": "neuro.core.n1_pending_candidate.v1",
            "candidate_id": candidate_id,
            "source_type": "observed_telemetry",
            "source_reference": f"NEURO CORE diagnostic reportVersion 10 sha256:{source_report_id}",
            "source_group_id": source_group_id,
            "source_report_id": source_report_id,
            "source_report_version": 10,
            "source_report_generated_at": generated_at,
            "source_trace_id": hashlib.sha256(trace["operation_id"].encode("utf-8")).hexdigest(),
            "cycle": trace["cycle"],
            "started_at": trace["started_at"],
            "finished_at": trace["finished_at"],
            "input_context": trace["decision_context"],
            "selection_context": trace["selection"],
            "observed_plan": trace["plan"],
            "observed_result": trace["result"],
            "observed_signal": trace["signal"],
            "post_outcome_context": trace["post_context"],
            "candidate_task": None,
            "review_status": "pending_review",
            "synthetic": False,
            "review": None,
            "training_eligible": False,
            "limitations": [
                "N1 task label has not been assigned by a human",
                "observed model acceptance is not independent proof of safety or success",
                "session groups are not independent devices or independent human reviewers",
            ],
        })

    if not rows:
        raise ValueError("report contains no completed N1 decision traces")
    outcomes = Counter(row["observed_result"]["outcome"] for row in rows)
    summary = {
        "source_report_version": 10,
        "source_report_generated_at": generated_at,
        "source_report_id": source_report_id,
        "source_report_sha256": source_report_id,
        "source_group_count": len(source_groups),
        "candidate_count": len(rows),
        "incomplete_trace_count": incomplete_trace_count,
        "review_status": "pending_review",
        "synthetic": False,
        "training_eligible": False,
        "outcomes": dict(sorted(outcomes.items())),
        "unique_operation_ids": len(seen),
        "privacy_policy": "device/app metadata, free-form goals, task titles, raw logs, and user identifiers excluded",
    }
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Full reportVersion 10 diagnostic export")
    parser.add_argument("--output", required=True, help="Pending-review candidate JSONL")
    parser.add_argument("--summary", help="Optional summary JSON path")
    args = parser.parse_args()
    rows, summary = extract_candidates(args.input)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    if args.summary:
        summary_path = Path(args.summary)
        if summary_path.exists():
            raise FileExistsError(f"refusing to overwrite existing summary: {summary_path}")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
