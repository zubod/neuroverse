# CORE EVOLUTION — architecture proposal

Status: research design; not connected to the live NEUROVERSE runtime.
Branch: `feature/core-evolution`
Version: `evolution.v0.1`

## 1. Purpose

CORE EVOLUTION is the controlled capability-growth subsystem for NEURO CORE. The initial eight N1 tasks are a bootstrap catalog, not a permanent ceiling. Evolution may discover gaps, propose new competencies, test them in isolation, and recommend promotion based on evidence.

The model is an analyst and proposer. It is never the authority that grants a capability, changes policy, edits the production runtime, or declares its own proposal successful.

## 2. Separation of responsibilities

- **Telemetry and memory** provide measured state, prior outcomes, failures, and provenance.
- **Gap analyzer** identifies recurring unmet needs and weak capability metrics.
- **Evolution planner** proposes a competency specification and measurable hypothesis.
- **Sandbox runner** tests only explicitly registered, bounded operations against synthetic or approved test fixtures. It has no production credentials, arbitrary network access, or unrestricted filesystem access.
- **Deterministic evaluator** checks schema, safety, repeatability, resource bounds, regression results, and evidence quality.
- **Capability registry** stores versioned lifecycle state and evidence references.
- **CORE supervisor** remains the only authorization boundary for live execution.

The existing N1 eight-task allow-list remains unchanged as the bootstrap interface. New capabilities are represented in a separate registry and cannot silently become N1 task IDs.

## 3. Competency lifecycle

1. `observed_gap`: a measurable weakness or repeated unmet need is recorded.
2. `proposed`: a proposal is produced using `schemas/evolution_proposal.schema.json`.
3. `screened`: deterministic policy checks reject malformed, duplicate, unsafe, unmeasurable, or over-broad proposals.
4. `sandboxed`: a reviewed test plan is run in an isolated environment with fixed inputs, time, memory, and operation limits.
5. `evaluated`: results are compared with a baseline and independent test cases.
6. `approved`: a trusted external approval process authorizes promotion. The model cannot approve its own proposal.
7. `active`: the capability is registered at a pinned version and exposed only through a narrow supervisor API.
8. `suspended` or `deprecated`: regression, drift, policy changes, or failed health checks disable the capability. Previous known-good versions remain available for rollback.

A proposal may also be rejected at any gate. Rejection and evidence are retained for audit.

## 4. Promotion gates

A capability cannot be activated merely because a model reports success. Promotion requires all applicable gates:

- a narrow purpose and explicit input/output contract;
- no arbitrary code or command execution from model output;
- least-privilege permissions and explicit resource ceilings;
- deterministic schema and policy validation, including a recorded screening result;
- reproducible sandbox results matching the proposal's fixture, filesystem, network, runtime, and memory limits;
- independent held-out tests that were not used to design or tune the capability;
- no forbidden action in the safety suite;
- no critical regression against the current baseline;
- every proposal-declared metric reported against a baseline, with sample size and uncertainty bounds; observed results must clear the predeclared target and baseline;
- trusted human/operator approval for any new executable behavior or production-facing permission.

Thresholds are capability-specific and must be set before evaluation. The system must not invent a passing threshold after seeing results.

## 5. What can evolve autonomously

Within the sandbox, CORE may autonomously:
- identify candidate gaps and rank them by measured impact;
- draft new competency proposals and test plans;
- compose already-approved low-risk primitives;
- generate candidate code as an inert artifact for static analysis and testing;
- run permitted experiments and summarize evidence;
- recommend promotion, revision, or rejection.

CORE may not autonomously:
- expand its own permissions or safety allow-lists;
- modify the supervisor, repair controller, policy, trust roots, or approval mechanism;
- deploy code to production or change Main/Production;
- access secrets, credentials, personal data, or unrestricted external services;
- mark a task complete without independent executor evidence;
- turn synthetic or self-generated data into human-reviewed ground truth.

## 6. Learning and durable memory

Store separate records for:
- observations and telemetry (with source and timestamp);
- hypotheses and proposals;
- experiment plans and exact fixture versions;
- raw results and evaluator reports;
- capability versions and lifecycle transitions;
- approval identity/source and rollback target.

Keep training data, validation data, and final held-out evaluation data separate. Model-generated examples remain untrusted until deterministic checks and independent review are complete. Preserve provenance and never silently move evaluation examples into training.

## 7. Failure handling and rollback

- Default to no activation when a gate is missing, times out, or returns an ambiguous result.
- Keep the currently active capability version unchanged until a candidate passes all gates.
- Activate by versioned registry update, not by overwriting the previous artifact.
- On health-check or regression failure, suspend the new version and restore the last known-good version.
- Record the incident and evidence; do not reset repair counters or bypass the existing repair controller.
- If EVOLUTION is unavailable, the original deterministic CORE and its eight bootstrap tasks continue to work.

## 8. Suggested interfaces

- `observe_gap(snapshot) -> GapRecord`
- `propose_competency(gap, context) -> Proposal`
- `screen_proposal(proposal, policy) -> ScreenResult`
- `run_sandbox(proposal_id, fixture_version, limits) -> ExperimentEvidence`
- `evaluate_candidate(proposal_id, baseline_id, held_out_suite) -> EvaluationReport`
- `request_promotion(proposal_id, evaluation_id) -> ApprovalRequest`
- `activate_version(proposal_id, approval_receipt) -> RegistryVersion`
- `suspend_version(capability_id, reason, evidence_id) -> LifecycleEvent`
- `rollback(capability_id, target_version, incident_id) -> RegistryVersion`

These are design contracts, not implemented runtime APIs.

## 9. Initial implementation sequence

1. Add proposal and registry schemas plus offline validators.
2. Build an append-only local registry and lifecycle transition tests.
3. Add deterministic screening and duplicate detection.
4. Add a sandbox adapter with explicit resource limits and no production credentials.
5. Add baseline/held-out evaluation and evidence reports.
6. Add external approval and versioned activation.
7. Integrate with CORE supervisor only after isolated tests pass.

## 10. Registry event-log integrity boundary

The local capability registry uses a SHA-256 hash chain over canonical JSON events. Replay rejects altered event contents, missing or reordered events, and predecessor mismatches. This is tamper-evidence for accidental corruption and unsophisticated edits, not cryptographic authentication: an actor able to rewrite the entire log can recompute an unkeyed chain. The registry does not verify human identity or approval signatures; an external trusted approval service must authenticate the operator and issue independently verifiable receipts before any real activation integration.

Hash-chained event logs are the current research format. Older unhashed logs are rejected rather than silently treated as trusted. Preserve legacy files unchanged and perform any future migration as a separately reviewed, auditable export/import operation.

## 11. Current evidence boundary

This document is an architecture proposal. It does not claim that CORE is conscious, self-training, self-modifying, or already integrated with NEUROVERSE. The existing N1 classifier, small seed datasets, and repair prototypes remain research components. No production behavior changes as part of this document.
