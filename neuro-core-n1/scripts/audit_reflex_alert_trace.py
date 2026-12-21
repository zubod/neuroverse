#!/usr/bin/env python3
"""Audit the ByteDance Reflex alert-trace source without promoting it into N1 labels.

Validates a locally downloaded JSONL release and emits aggregate counts only.
The report omits raw node tokens, IP-like identifiers, event strings, and job IDs.
This is an auxiliary telemetry-source auditor, not a trainer.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DATASET_ID = "bytedance-research/llm-training-alert-trace"
DATASET_REVISION = "89f843a78b1a278e430215cf23800c9fac6e43c0"
UPSTREAM_SOURCE_COMMIT = "c2d5e61ad1e3318c6e509b02e12cc0298852ff6e"
LICENSE = "CC-BY-4.0"
TOP_LEVEL_FIELDS = {"job_id", "start_time", "end_time", "gpu_generation", "ip_status", "events"}
EVENT_FIELDS = {"ip", "event_time", "event"}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _parse_time(value, field):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty timestamp string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field} is not a valid ISO-like timestamp") from exc
    if parsed.tzinfo is not None:
        return parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


class _JobComponents:
    """Union-find that keeps jobs sharing a pseudonymous node token together."""

    def __init__(self):
        self.parent = {}
        self.size = {}

    def add(self, job_id):
        self.parent[job_id] = job_id
        self.size[job_id] = 1

    def find(self, job_id):
        while self.parent[job_id] != job_id:
            self.parent[job_id] = self.parent[self.parent[job_id]]
            job_id = self.parent[job_id]
        return job_id

    def union(self, left, right):
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.size[left_root] < self.size[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        self.size[left_root] += self.size[right_root]

    def summary(self):
        sizes = [size for job_id, size in self.size.items() if self.find(job_id) == job_id]
        return len(sizes), max(sizes, default=0)


def audit_jsonl(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    seen_jobs = set()
    node_first_job = {}
    components = _JobComponents()
    jobs = 0
    events = 0
    nodes = set()
    health_counts = Counter()
    gpu_counts = Counter()
    event_types = set()
    jobs_with_events = 0
    events_outside_job_window = 0
    unmatched_event_nodes = 0

    def register_node(node_token, job_id):
        nodes.add(node_token)
        previous_job = node_first_job.get(node_token)
        if previous_job is None:
            node_first_job[node_token] = job_id
        else:
            components.union(job_id, previous_job)

    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_object)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON record: {exc}") from exc

            if not isinstance(row, dict) or set(row) != TOP_LEVEL_FIELDS:
                raise ValueError(f"{path}:{line_no}: unexpected top-level schema")
            job_id = row["job_id"]
            if not isinstance(job_id, str) or not job_id.strip() or job_id in seen_jobs:
                raise ValueError(f"{path}:{line_no}: missing or duplicate job_id")
            seen_jobs.add(job_id)
            components.add(job_id)

            start = _parse_time(row["start_time"], "start_time")
            end = _parse_time(row["end_time"], "end_time")
            if end < start:
                raise ValueError(f"{path}:{line_no}: end_time precedes start_time")

            gpu = row["gpu_generation"]
            if not isinstance(gpu, str) or not gpu.strip():
                raise ValueError(f"{path}:{line_no}: gpu_generation must be non-empty")
            gpu_counts[gpu] += 1

            status_map = row["ip_status"]
            if not isinstance(status_map, dict) or not status_map:
                raise ValueError(f"{path}:{line_no}: ip_status must be a non-empty object")
            for node_token, status in status_map.items():
                if not isinstance(node_token, str) or not node_token:
                    raise ValueError(f"{path}:{line_no}: invalid node token")
                if not isinstance(status, str) or status not in {"normal", "faulty"}:
                    raise ValueError(f"{path}:{line_no}: unsupported node-health label")
                register_node(node_token, job_id)
                health_counts[status] += 1

            job_events = row["events"]
            if not isinstance(job_events, list):
                raise ValueError(f"{path}:{line_no}: events must be a list")
            if job_events:
                jobs_with_events += 1
            for event in job_events:
                if not isinstance(event, dict) or set(event) != EVENT_FIELDS:
                    raise ValueError(f"{path}:{line_no}: unexpected event schema")
                node_token = event["ip"]
                if not isinstance(node_token, str) or not node_token:
                    raise ValueError(f"{path}:{line_no}: event node token must be non-empty")
                if node_token not in status_map:
                    unmatched_event_nodes += 1
                register_node(node_token, job_id)
                event_time = _parse_time(event["event_time"], "event_time")
                if event_time < start or event_time > end:
                    events_outside_job_window += 1
                event_type = event["event"]
                if not isinstance(event_type, str) or not event_type.strip():
                    raise ValueError(f"{path}:{line_no}: event type must be non-empty")
                event_types.add(event_type)
                events += 1
            jobs += 1

    if jobs == 0:
        raise ValueError("dataset is empty")

    component_count, largest_component = components.summary()
    return {
        "source": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "upstream_source_commit": UPSTREAM_SOURCE_COMMIT,
        "license": LICENSE,
        "jobs": jobs,
        "events": events,
        "distinct_node_tokens_across_release": len(nodes),
        "jobs_with_events": jobs_with_events,
        "node_health_counts": dict(sorted(health_counts.items())),
        "gpu_generation_job_counts": dict(sorted(gpu_counts.items())),
        "distinct_event_types": len(event_types),
        "events_outside_job_window": events_outside_job_window,
        "events_with_node_token_missing_from_job_status": unmatched_event_nodes,
        "job_components_linked_by_reused_node_tokens": component_count,
        "largest_linked_job_component": largest_component,
        "split_recommendation": "keep each linked job component in one split",
        "health_labels_documented_as_ground_truth": True,
        "human_review_status": "not established by the dataset card",
        "labels_are_core_task_labels": False,
        "n1_eight_class_training_eligible": False,
        "intended_use": "separate auxiliary telemetry-health research only",
        "privacy_note": "node tokens are pseudonymous and may recur; aggregate report omits tokens, event strings, and job IDs",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Local llm_alert_trace.jsonl path")
    parser.add_argument("--output", help="Optional aggregate JSON report path")
    args = parser.parse_args()
    report = audit_jsonl(args.input)
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        Path(args.output).write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
