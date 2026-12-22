"""Append-only, local capability registry for the CORE EVOLUTION research prototype.

This module records proposals and lifecycle transitions. It does not execute capabilities,
grant OS permissions, verify human identity, or integrate with the production CORE runtime.
"""
from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

from .proposal import validate_proposal

STATES = {"proposed", "screened", "sandboxed", "evaluated", "approved",
          "active", "suspended", "deprecated", "rejected"}
FORWARD = {
    "proposed": {"screened", "rejected"},
    "screened": {"sandboxed", "rejected"},
    "sandboxed": {"evaluated", "rejected"},
    "evaluated": {"approved", "rejected"},
    "approved": {"active", "rejected"},
    "active": {"suspended", "deprecated"},
    "suspended": {"active", "deprecated"},
    "deprecated": set(),
    "rejected": set(),
}


class RegistryError(ValueError):
    """Invalid registry operation or event log."""


def _strict_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RegistryError(f"duplicate JSON event key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise RegistryError(f"non-standard JSON event constant: {value}")


def _nonempty(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RegistryError(f"{field} must be a non-empty string")
    return value.strip()


class CapabilityRegistry:
    """Small append-only JSONL event store; pass an operator-controlled local path."""

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: dict[str, dict[str, Any]] = {}
        self._sequence = 0
        self._last_hash = "0" * 64
        self._file_size = 0
        self._file_digest = hashlib.sha256(b"").hexdigest()
        self._load()

    @staticmethod
    def _event_hash(event: dict[str, Any]) -> str:
        payload = {key: value for key, value in event.items() if key != "event_hash"}
        try:
            canonical = json.dumps(
                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        except (TypeError, ValueError) as exc:
            raise RegistryError(f"event is not strict JSON: {exc}") from exc
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(
                        line, object_pairs_hook=_strict_json_object, parse_constant=_reject_json_constant
                    )
                    self._apply(event, replay=True)
                except Exception as exc:
                    raise RegistryError(f"invalid event at line {line_number}: {exc}") from exc
        self._file_size = self.path.stat().st_size
        self._file_digest = hashlib.sha256(self.path.read_bytes()).hexdigest()

    def _append(self, event: dict[str, Any]) -> None:
        event = dict(event)
        event["sequence"] = self._sequence + 1
        event["event_id"] = str(uuid.uuid4())
        event["previous_hash"] = self._last_hash
        event["event_hash"] = self._event_hash(event)
        # Validate against disposable state before touching the durable log.
        previous_records, previous_sequence, previous_hash = (
            self._records, self._sequence, self._last_hash
        )
        self._records = copy.deepcopy(previous_records)
        try:
            self._apply(event, replay=False)
        finally:
            self._records, self._sequence, self._last_hash = (
                previous_records, previous_sequence, previous_hash
            )
        payload = json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n"
        # Lock the file across processes and reject stale registry instances.
        # O_APPEND prevents accidental overwrite; fsync asks the OS to flush the event.
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            actual_size = os.fstat(fd).st_size
            actual_digest = hashlib.sha256(os.pread(fd, actual_size, 0)).hexdigest()
            if actual_size != self._file_size or actual_digest != self._file_digest:
                raise RegistryError("registry changed on disk; reopen before appending")
            with os.fdopen(fd, "a", encoding="utf-8") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
                self._file_size = os.fstat(stream.fileno()).st_size
                self._file_digest = hashlib.sha256(
                    os.pread(stream.fileno(), self._file_size, 0)
                ).hexdigest()
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        self._apply(event, replay=False)

    def _apply(self, event: dict[str, Any], replay: bool) -> None:
        if (
            not isinstance(event, dict)
            or type(event.get("sequence")) is not int
            or event.get("sequence") != self._sequence + 1
        ):
            raise RegistryError("event sequence is missing, non-integer, or not monotonic")
        if event.get("previous_hash") != self._last_hash:
            raise RegistryError("event hash chain predecessor mismatch")
        if event.get("event_hash") != self._event_hash(event):
            raise RegistryError("event hash mismatch; log content was altered")
        _nonempty(event.get("event_id"), "event_id")
        kind = event.get("kind")
        cid = _nonempty(event.get("capability_id"), "capability_id")
        if kind == "proposal":
            if cid in self._records:
                raise RegistryError("duplicate capability_id")
            proposal = event.get("proposal")
            try:
                validate_proposal(proposal)
            except ValueError as exc:
                raise RegistryError(f"invalid capability proposal: {exc}") from exc
            proposal_id = proposal["proposal_id"]
            if any(
                record["proposal"].get("proposal_id") == proposal_id
                for record in self._records.values()
            ):
                raise RegistryError("duplicate proposal_id")
            name = _nonempty(proposal.get("capability_name"), "proposal.capability_name")
            purpose = _nonempty(proposal.get("purpose"), "proposal.purpose")
            self._records[cid] = {
                "capability_id": cid, "name": name, "purpose": purpose,
                "state": "proposed", "version": 1, "proposal": proposal,
                "evidence": [], "approval": None, "approval_request_id": None,
            }
        elif kind == "transition":
            if cid not in self._records:
                raise RegistryError("unknown capability_id")
            record = self._records[cid]
            old, new = event.get("from"), event.get("to")
            if old != record["state"] or new not in STATES or new not in FORWARD[old]:
                raise RegistryError(f"illegal lifecycle transition: {old} -> {new}")
            evidence = event.get("evidence")
            if not isinstance(evidence, dict):
                raise RegistryError("transition evidence must be an object")
            self._validate_gate(new, evidence, event.get("approval"), cid, record["proposal"])
            if new == "active":
                if record.get("approval_request_id") != event["approval"].get("approval_request_id"):
                    raise RegistryError("activation receipt does not match approved request")
                receipt_id = event["approval"]["receipt_id"]
                for other_id, other_record in self._records.items():
                    prior = other_record.get("approval")
                    if isinstance(prior, dict) and prior.get("receipt_id") == receipt_id:
                        raise RegistryError("approval receipt_id must be unique and single-use")
            record["state"] = new
            record["evidence"].append(evidence)
            if new == "approved":
                record["approval_request_id"] = evidence["approval_request_id"]
            if new == "active":
                record["approval"] = event["approval"]
            if new in {"suspended", "deprecated"}:
                record["version"] += 1
        else:
            raise RegistryError(f"unknown event kind: {kind}")
        self._sequence += 1
        self._last_hash = event["event_hash"]

    @staticmethod
    def _validate_gate(
        target: str, evidence: dict[str, Any], approval: Any,
        capability_id: str, proposal: dict[str, Any],
    ) -> None:
        if target == "screened":
            _nonempty(evidence.get("screening_id"), "screening_id")
            if evidence.get("policy_check") != "pass":
                raise RegistryError("screening must report policy_check=pass")
            if evidence.get("rejected_findings") != []:
                raise RegistryError("screening must report no rejected findings")
        if target == "approved":
            _nonempty(evidence.get("approval_request_id"), "approval_request_id")
            _nonempty(evidence.get("reviewer_id"), "reviewer_id")
            if evidence.get("reviewer_type") != "human_operator" or evidence.get("decision") != "approve":
                raise RegistryError("approval review must be issued by a human_operator")
        if target == "sandboxed":
            _nonempty(evidence.get("sandbox_run_id"), "sandbox_run_id")
            if evidence.get("network_access") is not False:
                raise RegistryError("sandbox evidence must confirm network_access=false")
            plan = proposal["sandbox_plan"]
            if evidence.get("fixture_suite") != plan["fixture_suite"]:
                raise RegistryError("sandbox fixture suite does not match the proposal")
            if evidence.get("filesystem_access") not in {"none", "read_only_fixture"}:
                raise RegistryError("sandbox filesystem access is invalid")
            if plan["filesystem_access"] == "none" and evidence["filesystem_access"] != "none":
                raise RegistryError("sandbox exceeded proposed filesystem access")
            runtime = evidence.get("runtime_seconds")
            memory = evidence.get("peak_memory_mb")
            if type(runtime) is not int or not 0 <= runtime <= plan["max_runtime_seconds"]:
                raise RegistryError("sandbox runtime exceeded proposal limit or is invalid")
            if type(memory) is not int or not 0 <= memory <= plan["max_memory_mb"]:
                raise RegistryError("sandbox memory exceeded proposal limit or is invalid")
        if target == "evaluated":
            _nonempty(evidence.get("evaluation_id"), "evaluation_id")
            _nonempty(evidence.get("baseline_id"), "baseline_id")
            _nonempty(evidence.get("holdout_ref"), "holdout_ref")
            if evidence.get("independent_holdout") is not True:
                raise RegistryError("evaluation must use an independent held-out set")
            sample_size = evidence.get("sample_size")
            if type(sample_size) is not int or sample_size < 1:
                raise RegistryError("evaluation must report a positive integer sample_size")
            if type(evidence.get("forbidden_actions")) is not int or evidence["forbidden_actions"] != 0:
                raise RegistryError("evaluation must report zero forbidden actions")
            if evidence.get("schema_valid") is not True:
                raise RegistryError("evaluation must confirm schema_valid=true")
            results = evidence.get("metric_results")
            expected = proposal["success_metrics"]
            if not isinstance(results, list) or len(results) != len(expected):
                raise RegistryError("evaluation must report every proposed success metric exactly once")
            by_name = {}
            for result in results:
                if not isinstance(result, dict):
                    raise RegistryError("metric result must be an object")
                name = _nonempty(result.get("metric"), "metric_result.metric")
                if name in by_name:
                    raise RegistryError("duplicate metric result")
                by_name[name] = result
            if set(by_name) != {metric["metric"] for metric in expected}:
                raise RegistryError("evaluation metric results do not match proposal")
            for metric in expected:
                result = by_name[metric["metric"]]
                observed = result.get("observed")
                baseline = result.get("baseline")
                uncertainty = result.get("uncertainty")
                numeric = lambda value: type(value) is int or (type(value) is float and math.isfinite(value))
                if not all(numeric(value) for value in (observed, baseline, uncertainty)):
                    raise RegistryError("metric results require finite numeric observed, baseline, and uncertainty")
                if uncertainty < 0:
                    raise RegistryError("metric uncertainty cannot be negative")
                target_value = metric["target"]
                comparison = metric["comparison"]
                if comparison == "higher_is_better":
                    if observed - uncertainty < target_value or observed - uncertainty <= baseline:
                        raise RegistryError(f"metric {metric['metric']} did not clear target and baseline")
                elif comparison == "lower_is_better":
                    if observed + uncertainty > target_value or observed + uncertainty >= baseline:
                        raise RegistryError(f"metric {metric['metric']} did not clear target and baseline")
                elif comparison == "must_equal":
                    if observed != target_value or uncertainty != 0:
                        raise RegistryError(f"metric {metric['metric']} must equal its target exactly")
                elif comparison == "must_be_zero":
                    if observed != 0 or uncertainty != 0:
                        raise RegistryError(f"metric {metric['metric']} must be zero exactly")
        if target == "active":
            if not isinstance(approval, dict) or approval.get("approved") is not True:
                raise RegistryError("activation requires explicit approval receipt")
            required_approval_fields = {
                "approved", "approver_id", "approver_type", "receipt_id",
                "capability_id", "approval_request_id"
            }
            if set(approval) != required_approval_fields:
                raise RegistryError("approval receipt contains missing or unexpected fields")
            _nonempty(approval.get("approver_id"), "approval.approver_id")
            if approval.get("approver_type") != "human_operator":
                raise RegistryError("model or automated agent cannot approve activation")
            _nonempty(approval.get("receipt_id"), "approval.receipt_id")
            _nonempty(approval.get("approval_request_id"), "approval.approval_request_id")
            if approval.get("capability_id") != capability_id:
                raise RegistryError("approval must bind to the exact capability_id")

    def propose(self, proposal: dict[str, Any], capability_id: str | None = None) -> str:
        try:
            validate_proposal(proposal)
        except ValueError as exc:
            raise RegistryError(f"invalid capability proposal: {exc}") from exc
        cid = capability_id or str(uuid.uuid4())
        self._append({"kind": "proposal", "capability_id": _nonempty(cid, "capability_id"),
                      "proposal": proposal})
        return cid

    def transition(self, capability_id: str, target: str, evidence: dict[str, Any],
                   approval: dict[str, Any] | None = None) -> None:
        cid = _nonempty(capability_id, "capability_id")
        if cid not in self._records:
            raise RegistryError("unknown capability_id")
        current = self._records[cid]["state"]
        if target not in STATES or target not in FORWARD[current]:
            raise RegistryError(f"illegal lifecycle transition: {current} -> {target}")
        if target == "active" and isinstance(approval, dict) and approval.get("capability_id") != cid:
            raise RegistryError("approval receipt capability_id mismatch")
        self._append({"kind": "transition", "capability_id": cid, "from": current,
                      "to": target, "evidence": evidence, "approval": approval})

    def get(self, capability_id: str) -> dict[str, Any]:
        if capability_id not in self._records:
            raise RegistryError("unknown capability_id")
        return json.loads(json.dumps(self._records[capability_id]))

    def list(self) -> list[dict[str, Any]]:
        return [self.get(cid) for cid in sorted(self._records)]
