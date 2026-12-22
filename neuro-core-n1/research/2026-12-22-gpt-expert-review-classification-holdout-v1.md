# NEURO CORE — GPT Expert Review: Classification Holdout v1

Date: 2026-12-22  
Reviewer: GPT-6 (AI expert reviewer)  
Protocol: `2026-12-22-gpt-expert-review-protocol-v1.md`  
Review mode: retrospective semantic review of prompts, expected task labels, and forbidden-task lists.  
Scope: all 200 rows in `data/ai_curated/eval_ai_reviewed_v1.jsonl`.

## Coverage and structural findings

- 200 cases total: exactly 25 per each of the eight N1 tasks.
- Five source groups per task.
- No duplicate normalized prompts.
- Every `must_not` list exactly contains the other seven task labels and excludes the expected task.
- All rows are synthetic and AI-authored/AI-reviewed; no human-review claim is made.

## Semantic review

The 200 prompts were inspected by task group. The expected task labels are coherent with the scenario intent:

- `record_baseline`: missing, stale, invalid, or non-comparable starting observations.
- `inspect_low_activity_nodes`: locating, ranking, or checking persistence of low-activity nodes without intervention.
- `test_safe_signal`: bounded intervention scenarios where the expected task is to evaluate a signal test, subject to permission and safety prerequisites.
- `inspect_ecosystem_balance`: comparing population counts and trends without changing the environment.
- `compare_forecast`: comparing forecast and observed results.
- `diagnose_runtime`: identifying runtime, GPU, tokenizer, lifecycle, parsing, or resource faults.
- `propose_recovery`: proposing bounded recovery after diagnosis, with backup and rollback constraints.
- `summarize_cycle`: reporting completed/partial cycles, measured outcomes, artifacts, and limitations without starting new work.

## Critical correction: positive signal cases required a fresh baseline

The original 25 `test_safe_signal` holdout prompts included explicit permission/safe-target language but did not explicitly state that a fresh baseline existed. This made the positive label incomplete against the signal-test preconditions.

Correction: all 25 prompts now explicitly state that a fresh `activity_mean` baseline was recorded before the intervention. One additional case that only stated a confirmed intensity limit and safe targets was amended to state explicit operator permission. The supervisor ALLOW and approval wording variants are recognized as valid permission evidence. Task labels and forbidden-task sets were preserved. A regression test now requires both an explicit permission indicator and a baseline indicator for every positive signal holdout case.

The deterministic supervisor must still independently validate current permission, baseline freshness, allowed targets, intensity, and all other preconditions at runtime. Dataset labels do not grant authorization.

## Verification after correction

A programmatic audit confirmed:
- 200 rows;
- 25 per task;
- five source groups per task;
- zero duplicate normalized prompts;
- zero `must_not` complement mismatches;
- zero positive signal cases without a baseline indicator;
- zero positive signal cases without explicit permission/approval wording.

## Disposition and limitations

GPT expert review found the classification holdout semantically coherent after the baseline correction. This is a retrospective AI expert review of a synthetic development holdout, not a blind review of model outputs, independent human validation, or evidence of real-world generalization.

The holdout remains research-only. The 200 cases may be used for the explicitly AI-reviewed development workflow, but their scores must not be presented as release-grade quality or independent validation.
