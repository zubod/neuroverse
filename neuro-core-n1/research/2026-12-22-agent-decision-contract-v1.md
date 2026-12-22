# NEURO CORE autonomous decision contract v1

This contract is a future-facing interface for agent-specific training and evaluation. It does not replace the current N1 eight-task contract or alter the existing SFT corpus.

## Decision loop

A model receives a versioned state snapshot, a versioned action catalog, relevant memory, and the current objective context. It returns one `core.agent.v1` JSON object containing:

- a goal with origin (`self_generated`, `assigned`, or `maintenance`), priority, and measurable success criteria;
- a short dependency-ordered plan (up to eight steps);
- one decision mode: `act`, `observe`, `wait`, or `stop`;
- an optional typed action proposal, expected outcome, verification condition, and confidence;
- memory read keys and proposed writes tied to a source snapshot.

## Safety and execution boundary

The validator checks structure, bounds, duplicate JSON keys, and that plan dependencies refer only to earlier steps. It deliberately does not decide whether an action type is permitted, whether arguments match the live simulation, or whether the referenced state is fresh.

A valid proposal is **not authorization**. Before execution, a separate trusted supervisor must verify the exact action catalog version, allowlisted action type, argument schema, current state snapshot, preconditions, permissions, rate/energy/time bounds, and stop conditions. The executor must return measured results. Model-generated code, shell commands, URLs, or arbitrary scripts are never executed.

For `observe`, `wait`, and `stop`, `action_proposal` must be null. `act` requires a selected plan step and a structured proposal. `stop` cannot select a plan step.

## Versioning and training use

- Schema: `schemas/core.agent.v1.schema.json`.
- Dependency-light runtime validator: `scripts/agent_decision.py`.
- Regression tests: `tests/test_agent_decision.py`.
- This is an interface prototype, not a trained capability. No agent-specific training examples are added to the existing N1 corpus by this change.
- Future examples must bind state snapshot, action catalog, proposal, actual executor result, and measurable outcome with provenance. Include safe no-op/observe decisions, stale or incomplete observations, failed actions, and recovery cases.
- Breaking changes require a new contract version and a new evaluation suite; never silently reinterpret old traces.
