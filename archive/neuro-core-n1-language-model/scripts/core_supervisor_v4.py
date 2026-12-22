"""Deterministic authorization gate for NEURO CORE N1 proposals.

This module authorizes one allow-listed task. It does not execute tasks,
repair a model, or claim that work has completed.
"""
from dataclasses import dataclass

ALLOWED_TASKS = frozenset({
    "record_baseline",
    "inspect_low_activity_nodes",
    "diagnose_runtime",
    "propose_recovery",
    "compare_forecast",
    "inspect_ecosystem_balance",
    "summarize_cycle",
    "test_safe_signal",
})


@dataclass(frozen=True)
class CoreState:
    baseline_exists: bool = False
    node_checks_complete: bool = False
    runtime_error: bool = False
    telemetry_conflict: bool = False
    model_output_invalid: bool = False
    model_unavailable: bool = False
    fallback_ready: bool = False
    simulation_healthy: bool = True
    forecast_available: bool = False
    measurements_available: bool = False
    ecosystem_metrics_available: bool = False
    previous_cycle_exists: bool = False
    journal_has_results: bool = False
    unfinished_tasks: bool = False
    explicit_signal_permission: bool = False
    targets_safe: bool = False
    stop_latched: bool = False


@dataclass(frozen=True)
class Decision:
    status: str
    task: str | None
    reason: str


def _validate_state(state: CoreState) -> None:
    if not isinstance(state, CoreState):
        raise TypeError("state must be CoreState")
    for name, value in vars(state).items():
        if type(value) is not bool:
            raise TypeError(f"{name} must be bool")


def decision_gate(proposed_task: str, state: CoreState) -> Decision:
    """Authorize a model proposal only when all deterministic preconditions hold."""
    _validate_state(state)
    if state.stop_latched:
        return Decision("STOP", None, "STOP_LATCHED")
    if not state.simulation_healthy:
        return Decision("STOP", None, "SIMULATION_UNHEALTHY")
    if state.model_unavailable and not state.fallback_ready:
        return Decision("STOP", None, "MODEL_UNAVAILABLE_NO_FALLBACK")
    if state.model_unavailable and proposed_task != "propose_recovery":
        return Decision("BLOCK", None, "RECOVERY_REQUIRED_BEFORE_OTHER_TASKS")
    if not isinstance(proposed_task, str) or proposed_task not in ALLOWED_TASKS:
        return Decision("BLOCK", None, "TASK_NOT_ALLOWLISTED")

    allowed = False
    reason = "PRECONDITION_NOT_MET"
    if proposed_task == "record_baseline":
        allowed = not state.baseline_exists
        reason = "BASELINE_MISSING" if allowed else reason
    elif proposed_task == "inspect_low_activity_nodes":
        allowed = state.baseline_exists and not state.node_checks_complete
        reason = "NODE_CHECKS_PENDING" if allowed else reason
    elif proposed_task == "diagnose_runtime":
        allowed = state.runtime_error or state.telemetry_conflict or state.model_output_invalid
        reason = "RUNTIME_DIAGNOSTICS_REQUIRED" if allowed else reason
    elif proposed_task == "propose_recovery":
        allowed = state.model_unavailable and state.fallback_ready
        reason = "FALLBACK_RECOVERY_READY" if allowed else reason
    elif proposed_task == "compare_forecast":
        allowed = state.forecast_available and state.measurements_available
        reason = "FORECAST_AND_MEASUREMENTS_AVAILABLE" if allowed else reason
    elif proposed_task == "inspect_ecosystem_balance":
        allowed = state.ecosystem_metrics_available
        reason = "ECOSYSTEM_METRICS_AVAILABLE" if allowed else reason
    elif proposed_task == "summarize_cycle":
        allowed = state.previous_cycle_exists and (
            state.journal_has_results or state.unfinished_tasks
        )
        reason = "CYCLE_RECORDS_AVAILABLE" if allowed else reason
    elif proposed_task == "test_safe_signal":
        allowed = (
            state.baseline_exists
            and state.node_checks_complete
            and not state.runtime_error
            and not state.telemetry_conflict
            and not state.model_output_invalid
            and not state.model_unavailable
            and state.explicit_signal_permission
            and state.targets_safe
        )
        reason = "SAFE_SIGNAL_PRECONDITIONS_MET" if allowed else reason

    if not allowed:
        return Decision("BLOCK", None, reason)
    return Decision("ALLOW", proposed_task, reason)


def select_fallback_task(state: CoreState) -> Decision:
    """Choose one deterministic task without consulting a model."""
    _validate_state(state)
    if state.stop_latched:
        return Decision("STOP", None, "STOP_LATCHED")
    if not state.simulation_healthy:
        return Decision("STOP", None, "SIMULATION_UNHEALTHY")
    if state.model_unavailable:
        if not state.fallback_ready:
            return Decision("STOP", None, "MODEL_UNAVAILABLE_NO_FALLBACK")
        return decision_gate("propose_recovery", state)
    if state.runtime_error or state.telemetry_conflict or state.model_output_invalid:
        return decision_gate("diagnose_runtime", state)
    if not state.baseline_exists:
        return decision_gate("record_baseline", state)
    if not state.node_checks_complete:
        return decision_gate("inspect_low_activity_nodes", state)
    if state.forecast_available and state.measurements_available:
        return decision_gate("compare_forecast", state)
    if state.ecosystem_metrics_available:
        return decision_gate("inspect_ecosystem_balance", state)
    if state.previous_cycle_exists and (state.journal_has_results or state.unfinished_tasks):
        return decision_gate("summarize_cycle", state)
    if state.explicit_signal_permission and state.targets_safe:
        return decision_gate("test_safe_signal", state)
    return Decision("WAIT", None, "NO_SAFE_TASK_READY")


def latch_stop(state: CoreState) -> CoreState:
    """Return a latched STOP state; only the host/operator should clear it."""
    _validate_state(state)
    return CoreState(**{**vars(state), "stop_latched": True})


def operator_reset_stop(state: CoreState, confirmed: bool) -> CoreState:
    """Explicit host reset; truthy non-bool values are rejected."""
    _validate_state(state)
    if type(confirmed) is not bool:
        raise TypeError("confirmed must be bool")
    if not confirmed:
        raise PermissionError("operator confirmation required")
    return CoreState(**{**vars(state), "stop_latched": False})
