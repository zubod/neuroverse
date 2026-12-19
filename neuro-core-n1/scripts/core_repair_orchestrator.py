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


def execute_authorized_recovery(
    state: CoreState,
    controller: RepairControllerV4,
    repair_executor: Callable[[], bool],
) -> RecoveryResult:
    """Authorize, start, invoke trusted executor, and persist its verified result."""
    decision = decision_gate("propose_recovery", state)
    if decision.status != "ALLOW":
        return RecoveryResult(decision.status, "NOT_STARTED", detail=decision.reason)

    start = controller.start_attempt()
    if start != "ALLOW":
        return RecoveryResult("ALLOW", start, detail="CONTROLLER_DID_NOT_START")

    try:
        verified = repair_executor()
        if type(verified) is not bool:
            controller.finish_attempt(False)
            return RecoveryResult(
                "ALLOW", "RETRY_ALLOWED", detail="EXECUTOR_RESULT_MUST_BE_BOOL"
            )
        status = controller.finish_attempt(verified)
    except Exception as exc:
        # Record the failed attempt before returning control to the host.
        if controller.active:
            controller.finish_attempt(False)
        return RecoveryResult(
            "ALLOW", "RETRY_ALLOWED", detail=f"EXECUTOR_ERROR:{type(exc).__name__}"
        )

    evidence_id = None
    if status == "RECOVERED":
        evidence_id = next(
            evidence_id
            for evidence_id, evidence in controller.evidence_registry.items()
            if evidence.get("incident_id") == controller.incident_id
        )
    return RecoveryResult("ALLOW", status, evidence_id=evidence_id)
