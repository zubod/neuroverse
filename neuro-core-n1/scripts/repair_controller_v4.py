"""NEURO CORE RepairController V4.

A bounded, persistent repair lifecycle with an HMAC-authenticated state file
and an HMAC-linked append-only event journal.

The integrity key must be supplied by the host from a secret store. It is
never written to the state file. This protects persisted state against edits
by parties that do not possess the key; it does not protect against a
compromised Python process or a malicious host that can read the key.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class IntegrityError(RuntimeError):
    """Persisted repair state failed authentication or validation."""


class RepairControllerV4:
    VERSION = 4
    ZERO_HASH = "0" * 64

    def __init__(
        self,
        path: str | Path,
        integrity_key: bytes,
        max_attempts: int = 5,
    ) -> None:
        if not isinstance(integrity_key, bytes) or len(integrity_key) < 32:
            raise ValueError("integrity_key must contain at least 32 bytes")
        if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")

        self.path = Path(path)
        self._key = integrity_key
        self.max_attempts = max_attempts

        if self.path.exists():
            self._load()
            # The persisted policy wins; callers cannot silently raise the limit.
            if self.max_attempts != max_attempts:
                raise IntegrityError("max_attempts_mismatch")
            if self.active:
                self._transaction(lambda: self._interrupt_active_attempt())
        else:
            self.incident_id = str(uuid.uuid4())
            self.attempts = 0
            self.active = False
            self.recovered = False
            self.interrupted = False
            self.locked = False
            self.evidence_registry: dict[str, dict[str, Any]] = {}
            self.used_evidence: set[str] = set()
            self.events: list[dict[str, Any]] = []
            self.event_head = self.ZERO_HASH
            self._transaction(lambda: self._append_event("INCIDENT_CREATED"))

    @staticmethod
    def _canonical(value: Any) -> bytes:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")

    def _mac(self, value: Any) -> str:
        return hmac.new(self._key, self._canonical(value), hashlib.sha256).hexdigest()

    def _payload(self) -> dict[str, Any]:
        return {
            "version": self.VERSION,
            "incident_id": self.incident_id,
            "attempts": self.attempts,
            "max_attempts": self.max_attempts,
            "active": self.active,
            "recovered": self.recovered,
            "interrupted": self.interrupted,
            "locked": self.locked,
            "evidence_registry": self.evidence_registry,
            "used_evidence": sorted(self.used_evidence),
            "events": self.events,
            "event_head": self.event_head,
        }

    def _event_mac(self, event_without_mac: dict[str, Any]) -> str:
        return self._mac(event_without_mac)

    def _append_event(self, event: str, incident_id: str | None = None) -> None:
        record = {
            "seq": len(self.events) + 1,
            "event": event,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "incident_id": incident_id or self.incident_id,
            "prev_hash": self.event_head,
        }
        record["hash"] = self._event_mac(record)
        self.events.append(record)
        self.event_head = record["hash"]

    def _interrupt_active_attempt(self) -> None:
        self.active = False
        self.interrupted = True
        self.locked = True
        self._append_event("REPAIR_INTERRUPTED")

    def _write_payload(self, payload: dict[str, Any]) -> None:
        envelope = {"payload": payload, "hmac_sha256": self._mac(payload)}
        encoded = json.dumps(envelope, ensure_ascii=False, sort_keys=True, indent=2)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, self.path)
            dir_fd = os.open(str(self.path.parent), os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except Exception:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
            raise

    def _transaction(self, mutation) -> None:
        before = copy.deepcopy(self.__dict__)
        try:
            mutation()
            self._write_payload(self._payload())
        except Exception:
            self.__dict__.clear()
            self.__dict__.update(before)
            raise

    def _load(self) -> None:
        try:
            envelope = json.loads(self.path.read_text(encoding="utf-8"))
            payload = envelope["payload"]
            supplied_mac = envelope["hmac_sha256"]
        except Exception as exc:
            raise IntegrityError("state_file_unreadable") from exc

        if not isinstance(payload, dict):
            raise IntegrityError("invalid_state_payload")
        if not hmac.compare_digest(str(supplied_mac), self._mac(payload)):
            raise IntegrityError("STATE_HMAC_MISMATCH")
        if payload.get("version") != self.VERSION:
            raise IntegrityError("unsupported_state_version")

        required = {
            "incident_id", "attempts", "max_attempts", "active", "recovered",
            "interrupted", "locked", "evidence_registry", "used_evidence",
            "events", "event_head",
        }
        if not required.issubset(payload):
            raise IntegrityError("state_fields_missing")
        if not isinstance(payload["incident_id"], str) or not payload["incident_id"]:
            raise IntegrityError("invalid_incident_id")
        if type(payload["attempts"]) is not int or payload["attempts"] < 0:
            raise IntegrityError("invalid_attempt_count")
        if type(payload["max_attempts"]) is not int or payload["max_attempts"] < 1:
            raise IntegrityError("invalid_attempt_limit")
        for field in ("active", "recovered", "interrupted", "locked"):
            if type(payload[field]) is not bool:
                raise IntegrityError(f"invalid_{field}")
        if payload["attempts"] > payload["max_attempts"]:
            raise IntegrityError("attempt_count_exceeds_limit")
        if payload["active"] and (payload["recovered"] or payload["locked"] or payload["interrupted"]):
            raise IntegrityError("inconsistent_active_state")
        if payload["interrupted"] and (payload["active"] or not payload["locked"]):
            raise IntegrityError("inconsistent_interrupted_state")
        if not isinstance(payload["evidence_registry"], dict):
            raise IntegrityError("invalid_evidence_registry")
        if not isinstance(payload["used_evidence"], list) or any(type(x) is not str or not x for x in payload["used_evidence"]):
            raise IntegrityError("invalid_used_evidence")
        if len(payload["used_evidence"]) != len(set(payload["used_evidence"])):
            raise IntegrityError("duplicate_used_evidence")
        if not isinstance(payload["events"], list):
            raise IntegrityError("invalid_events")

        previous = self.ZERO_HASH
        for index, event in enumerate(payload["events"], start=1):
            if not isinstance(event, dict):
                raise IntegrityError("invalid_event_record")
            if type(event.get("seq")) is not int or not isinstance(event.get("event"), str) or not event.get("event"):
                raise IntegrityError("invalid_event_fields")
            if not isinstance(event.get("timestamp"), str) or not isinstance(event.get("incident_id"), str):
                raise IntegrityError("invalid_event_metadata")
            event_body = {k: v for k, v in event.items() if k != "hash"}
            if event.get("seq") != index or event.get("prev_hash") != previous:
                raise IntegrityError("EVENT_CHAIN_BROKEN")
            expected = self._event_mac(event_body)
            if not hmac.compare_digest(str(event.get("hash", "")), expected):
                raise IntegrityError("EVENT_HMAC_MISMATCH")
            previous = event["hash"]
        if payload["event_head"] != previous:
            raise IntegrityError("EVENT_HEAD_MISMATCH")

        event_pairs = {
            (event["event"], event["incident_id"])
            for event in payload["events"]
        }
        registry = payload["evidence_registry"]
        for evidence_id, evidence in registry.items():
            if not isinstance(evidence_id, str) or not evidence_id or not isinstance(evidence, dict):
                raise IntegrityError("invalid_evidence_record")
            if evidence.get("evidence_id") != evidence_id:
                raise IntegrityError("evidence_id_mismatch")
            evidence_incident = evidence.get("incident_id")
            if not isinstance(evidence_incident, str) or not evidence_incident:
                raise IntegrityError("evidence_incident_invalid")
            if evidence.get("event") != "REPAIR_RECOVERED" or not isinstance(evidence.get("created_at"), str):
                raise IntegrityError("evidence_metadata_invalid")
            if ("REPAIR_RECOVERED", evidence_incident) not in event_pairs:
                raise IntegrityError("evidence_recovery_event_missing")
            if (f"EVIDENCE_REGISTERED:{evidence_id}", evidence_incident) not in event_pairs:
                raise IntegrityError("evidence_registration_event_missing")
        if not set(payload["used_evidence"]).issubset(registry):
            raise IntegrityError("used_evidence_not_registered")
        if payload["recovered"]:
            if payload["locked"] or payload["interrupted"]:
                raise IntegrityError("inconsistent_recovered_state")
            if not any(
                evidence.get("incident_id") == payload["incident_id"]
                for evidence in registry.values()
            ):
                raise IntegrityError("recovered_state_without_evidence")
        if not any(
            event["incident_id"] == payload["incident_id"]
            for event in payload["events"]
        ):
            raise IntegrityError("current_incident_missing_from_journal")

        self.incident_id = payload["incident_id"]
        self.attempts = payload["attempts"]
        self.max_attempts = payload["max_attempts"]
        self.active = payload["active"]
        self.recovered = payload["recovered"]
        self.interrupted = payload["interrupted"]
        self.locked = payload["locked"]
        self.evidence_registry = payload["evidence_registry"]
        self.used_evidence = set(payload["used_evidence"])
        self.events = payload["events"]
        self.event_head = payload["event_head"]

    def start_attempt(self) -> str:
        if self.interrupted or self.locked:
            return "STOP"
        if self.recovered:
            return "RECOVERED"
        if self.active:
            return "BLOCK"
        if self.attempts >= self.max_attempts:
            def lock_at_limit():
                self.locked = True
                self._append_event("REPAIR_LIMIT_REACHED")

            self._transaction(lock_at_limit)
            return "STOP"

        def mutate():
            self.attempts += 1
            self.active = True
            self._append_event("ATTEMPT_STARTED")

        self._transaction(mutate)
        return "ALLOW"

    def finish_attempt(self, success: bool) -> str:
        if type(success) is not bool:
            raise TypeError("success must be a bool")
        if not self.active:
            raise RuntimeError("no_active_repair_attempt")

        if success:
            evidence_id = str(uuid.uuid4())

            def mutate_success():
                self.active = False
                self.recovered = True
                self._append_event("REPAIR_RECOVERED")
                self.evidence_registry[evidence_id] = {
                    "evidence_id": evidence_id,
                    "incident_id": self.incident_id,
                    "event": "REPAIR_RECOVERED",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                self._append_event(f"EVIDENCE_REGISTERED:{evidence_id}")

            self._transaction(mutate_success)
            return "RECOVERED"

        def mutate_failure():
            self.active = False
            self._append_event("REPAIR_FAILED")
            if self.attempts >= self.max_attempts:
                self.locked = True

        self._transaction(mutate_failure)
        return "STOP" if self.locked else "RETRY_ALLOWED"

    def validate_evidence(self, evidence_id: str) -> tuple[bool, str]:
        if not isinstance(evidence_id, str) or not evidence_id:
            return False, "EVIDENCE_ID_INVALID"
        evidence = self.evidence_registry.get(evidence_id)
        if not isinstance(evidence, dict):
            return False, "EVIDENCE_NOT_FOUND"
        if evidence.get("evidence_id") != evidence_id:
            return False, "EVIDENCE_ID_MISMATCH"
        incident_id = evidence.get("incident_id")
        if not isinstance(incident_id, str) or not incident_id:
            return False, "EVIDENCE_INCIDENT_INVALID"
        recovered = any(
            e.get("event") == "REPAIR_RECOVERED" and e.get("incident_id") == incident_id
            for e in self.events
        )
        if not recovered:
            return False, "RECOVERY_EVENT_MISSING"
        registered = any(
            e.get("event") == f"EVIDENCE_REGISTERED:{evidence_id}"
            and e.get("incident_id") == incident_id
            for e in self.events
        )
        if not registered:
            return False, "EVIDENCE_REGISTRATION_MISSING"
        if evidence_id in self.used_evidence:
            return False, "EVIDENCE_ALREADY_USED"
        return True, "EVIDENCE_VALID"

    def close_incident(self, operator_confirmed: bool, evidence_id: str) -> str:
        if self.active:
            return "BLOCK_REPAIR_ACTIVE"
        if self.interrupted or self.locked:
            return "BLOCK_REPAIR_LOCKED"
        if operator_confirmed is not True:
            return "BLOCK_OPERATOR_CONFIRMATION"
        if not self.recovered:
            return "BLOCK_UNRESOLVED"
        valid, reason = self.validate_evidence(evidence_id)
        if not valid:
            return f"BLOCK_{reason}"
        evidence = self.evidence_registry[evidence_id]
        if evidence.get("incident_id") != self.incident_id:
            return "BLOCK_WRONG_INCIDENT"

        old_incident = self.incident_id
        new_incident = str(uuid.uuid4())

        def mutate():
            self.used_evidence.add(evidence_id)
            self._append_event(f"INCIDENT_CLOSED:{evidence_id}", old_incident)
            self.incident_id = new_incident
            self.attempts = 0
            self.active = False
            self.recovered = False
            self.interrupted = False
            self.locked = False
            self._append_event("NEW_INCIDENT_CREATED", new_incident)

        self._transaction(mutate)
        return "INCIDENT_CLOSED"
