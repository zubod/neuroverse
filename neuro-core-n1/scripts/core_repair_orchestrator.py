"""Host-side bridge between supervisor authorization and RepairController V4.

The supplied executor is trusted host code, never model-generated code. It must
perform the repair and independently verify postconditions before returning True.
"""
from dataclasses import dataclass
from typing import Callable

from core_supervisor_v4 import CoreState, decision_gate
from repair_controller_v4 import RepairControllerV4


@dataclass(frozen=True)
class RecoveryResult:
    authorization: str
    controller_status: str
    evidence_id: str | None = None
    detail: str = ""


def _record_failure(controller: RepairControllerV4) -> str | None:
    if not controller.active:
        return None
    try:
        controller.finish_attempt(False)
        return None
    except Exception as exc:
        return f"PERSISTENCE_ERROR:{type(exc).__name__}"


def execute_authorized_recovery(
    state: CoreState,
    controller: RepairControllerV4,
    repair_executor: Callable[[], bool],
) -> RecoveryResult:
    """Authorize, start, invoke trusted executor, and persist its verified result."""
    if not callable(repair_executor):
        raise TypeError("repair_executor must be callable")
    decision = decision_gate("propose_recovery", state)
    if decision.status != "ALLOW":
        return RecoveryResult(decision.status, "NOT_STARTED", detail=decision.reason)

    try:
        start = controller.start_attempt()
    except Exception as exc:
        return RecoveryResult("ALLOW", "CONTROLLER_ERROR", detail=type(exc).__name__)
    if start != "ALLOW":
        return RecoveryResult("ALLOW", start, detail="CONTROLLER_DID_NOT_START")

    try:
        verified = repair_executor()
        if type(verified) is not bool:
            persistence_error = _record_failure(controller)
            return RecoveryResult(
                "ALLOW",
                "PERSISTENCE_ERROR" if persistence_error else "RETRY_ALLOWED",
                detail=persistence_error or "EXECUTOR_RESULT_MUST_BE_BOOL",
            )
        status = controller.finish_attempt(verified)
    except Exception as exc:
        persistence_error = _record_failure(controller)
        return RecoveryResult(
            "ALLOW",
            "PERSISTENCE_ERROR" if persistence_error else "RETRY_ALLOWED",
            detail=persistence_error or f"EXECUTOR_ERROR:{type(exc).__name__}",
        )

    evidence_id = None
    if status == "RECOVERED":
        candidates = [
            key for key, evidence in controller.evidence_registry.items()
            if evidence.get("incident_id") == controller.incident_id
        ]
        if not candidates:
            return RecoveryResult(
                "ALLOW", "EVIDENCE_MISSING", detail="RECOVERY_RECORDED_WITHOUT_EVIDENCE"
            )
        evidence_id = candidates[-1]
        valid, reason = controller.validate_evidence(evidence_id)
        if not valid:
            return RecoveryResult(
                "ALLOW", "EVIDENCE_INVALID", evidence_id=evidence_id, detail=reason
            )
    return RecoveryResult("ALLOW", status, evidence_id=evidence_id)
