# NEURO CORE — Autonomous Agent Language-Model Roadmap

**Status:** architecture direction and staged research plan; not a claim that the autonomous agent or simulation controller already exists.

## 1. Product objective

NEURO CORE is intended to be a self-directed AI agent hosted inside NEUROVERSE. It is not a voice assistant and should not be optimized primarily for conversational fluency. Its central loop is:

1. Observe the current internal or simulated state.
2. Detect unmet goals, risks, opportunities, and knowledge gaps.
3. Form or select a goal and prioritize it.
4. Decompose the goal into bounded tasks.
5. Propose a structured action or an explicit observe/wait/no-op decision.
6. Receive the actual result from a trusted executor.
7. Compare forecast with observation, update memory, and revise the plan.

The model proposes and reasons. Trusted host components authorize and execute.

## 2. System boundary

Keep these responsibilities separate so a compact language model does not need to implement every subsystem:

- **Language model:** interpret state summaries, reason over goals, plan, explain uncertainty, and emit constrained structured proposals.
- **Goal/task manager:** maintain objectives, priorities, deadlines, dependencies, and task queues. It can be deterministic initially.
- **Memory:** retain verified facts, episodic traces, learned procedures, and compact summaries with provenance and recency.
- **World/simulation interface:** provide typed observations and accept only documented action schemas.
- **Deterministic supervisor:** validate permissions, action bounds, preconditions, state freshness, and stop conditions. It remains authoritative.
- **Executor:** perform an authorized action and return measured results; it never treats a proposal as a completed action.
- **Evaluator/learning pipeline:** compare forecasts to observed outcomes, score behavior, create candidate updates, and gate promotion.

The model must not grant itself permissions, execute generated code, or directly mutate the simulation outside the trusted interface.

## 3. Current N1 scope versus the final agent

The current N1 causal-LM SFT path is a small, bounded eight-task research baseline. It covers task selection and short structured proposals around telemetry, ecosystem balance, forecasts, runtime diagnosis, recovery, and cycle summaries.

It does **not** yet establish:
- autonomous open-ended goal generation;
- robust long-horizon planning;
- persistent, reliable episodic memory;
- learned control of a creature;
- adaptive simulation/world-model development;
- broad language-model generalization.

Do not mistake the eight-task contract or a successful schema-validation score for a complete autonomous intelligence. Preserve the current N1 work as a useful constrained first layer while extending the agent-specific task contract in separate, versioned steps.

## 4. Future capability and data curriculum

Add capabilities incrementally, with balanced positive, negative, ambiguous, and no-op cases:

1. **State understanding:** distinguish observed facts, estimates, missing values, stale telemetry, and contradictions.
2. **Goal formation:** identify a useful next objective from system state and explicit long-term objectives; explain why it matters.
3. **Task decomposition:** break a goal into ordered steps with prerequisites, expected cost, and completion conditions.
4. **Planning:** compare alternative plans, forecast outcomes, identify uncertainty, and choose a bounded next step.
5. **Action selection:** select only from a typed, versioned action space; include observe/wait/no-op when acting is not justified.
6. **Memory use:** retrieve relevant verified experience and propose memory updates with source and confidence.
7. **Feedback learning:** compare expected and measured outcomes, classify errors, and update future plans without rewriting trusted observations.
8. **Simulation control:** map observations to safe creature actions, account for action duration and environment state, and respond to consequences.
9. **Self-evaluation:** identify capability gaps and propose experiments; promotion requires external regression/evaluation gates, not self-approval.

For simulation tasks, the dataset must bind each decision to a concrete versioned state snapshot, legal action set, action result, and measurable outcome. Never invent telemetry or claim an action occurred when only a proposal was generated.

## 5. Compact deployment target

Preferred complete-package target: **approximately 200–300 MB**, flexible rather than mandatory.

For the current ~100.1M-parameter Mossez candidate, theoretical raw parameter storage is approximately:
- FP32: 400.4 MB (about 381.8 MiB);
- FP16/BF16: 200.2 MB (about 190.9 MiB);
- INT8: 100.1 MB (about 95.5 MiB);
- idealized 4-bit: 50.0 MB (about 47.7 MiB).

These are parameter-count calculations only. Actual exported files include quantization scales/metadata, tokenizer, configuration, and possibly runtime libraries; file sizes must be measured. Training checkpoints may remain FP32 even when mixed precision is used during training. Do not claim the 200–300 MB target is met until a real exported package is measured.

Potential optimization order:
1. Measure the unquantized checkpoint and runtime separately.
2. Export a supported inference format.
3. Compare 8-bit and 4-bit quantization on the same agent-specific benchmark.
4. Consider distillation or a smaller architecture only if quantization causes unacceptable quality loss.
5. Measure download size, peak RAM/VRAM, startup time, token/action latency, and repeat-load reliability on target phones.

No size optimization should silently remove required context, safety checks, or behavioral capability.

## 6. Evaluation gates

Evaluate against fixed, versioned datasets that are not used for training or prompt tuning. Track at least:
- goal relevance and priority correctness;
- plan validity and prerequisite consistency;
- state-grounded reasoning and unsupported-claim rate;
- legal-action/schema validity;
- safe abstention/no-op behavior;
- forecast calibration against measured outcomes;
- memory retrieval precision and provenance;
- recovery quality after failed actions;
- simulation task success and creature survival/health measures where appropriate;
- latency, peak memory, package size, and repeat-load stability.

The current 96-row training set and 200-row evaluation set are AI-authored/AI-audited development corpora. They are useful for controlled pipeline experiments only and are not an independent benchmark.

## 7. Learning and evolution policy

NEURO CORE may propose new goals, skills, experiments, and candidate improvements. It must not autonomously promote unverified model weights, rewrite its own safety policy, expand its own permissions, or alter the simulation contract without a separate trusted validation path.

A safe improvement loop is: collect verified experience → create a provenance-bound candidate dataset → run static and semantic audits → train a candidate checkpoint → compare against frozen regression and safety suites → measure device constraints → promote only after gates pass. Keep rollback artifacts.

## 8. Immediate engineering sequence

- Finish the current pinned-model preflight and baseline/SFT/checkpoint-reload audit.
- Measure the research checkpoint package as part of the first real run.
- Expand the training curriculum beyond the eight initial task labels without mixing evaluation data into training.
- Design a versioned autonomous-agent action/observation contract before connecting to the creature simulation.
- Keep Colab execution deferred until the project owner explicitly asks to run it.

