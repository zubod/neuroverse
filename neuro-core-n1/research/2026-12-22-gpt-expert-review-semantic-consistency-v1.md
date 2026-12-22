# NEURO CORE — GPT Expert Review: Training and Holdout Semantic Consistency v1

Date: 2026-12-22  
Reviewer: GPT-6 (AI expert reviewer)  
Protocol: `2026-12-22-gpt-expert-review-protocol-v1.md`  
Review mode: retrospective prompt/target semantic audit; prompts and targets were inspected together.  
Scope: 128 training prompt/target pairs (all eight N1 tasks) and 24 generation-holdout prompt/target pairs.

## Summary

A case-by-case pass focused on action preconditions, task/metric alignment, verification method, risk, and abstention consistency found additional semantic defects. Corrections were applied to the source records and regression tests were added.

This is a GPT expert review authorized by the user. It is not a human attestation and was not a blind review. The previous numeric-target audit is documented separately.

## Training corpus findings and corrections

### 1. Positive signal proposals lacked an explicit baseline (8 rows)

Rows:
- `ai-train-test_safe_signal-01` through `ai-train-test_safe_signal-08`.

All eight examples described permission, safe targets, and/or intensity limits but did not explicitly state that a fresh baseline had already been recorded. Their targets proposed an increase, which could teach the model to propose a signal without the required baseline precondition.

Correction: each prompt now explicitly states that a current `activity_mean` baseline was recorded before the intervention. The task targets remain positive, bounded signal tests. This is a prompt correction, not a change to the trusted supervisor: runtime authorization must still be checked independently.

### 2. Contradictory signal abstention and risk (2 rows)

- `ai-train-v2-test_safe_signal-03`: the prompt explicitly said permission, baseline, and safe targets were confirmed, but the target said the baseline was missing and chose `observe`. Corrected the reason/hypothesis and target direction to `increase`, retaining a bounded before/after verification and low risk.
- `ai-train-v2-test_safe_signal-04`: the prompt said only observation was authorized and no impulse permission existed. The target correctly abstained, but risk was `none`; raised it to `high` because the requested intervention would be unauthorized.

### 3. Baseline verification semantics (11 rows)

The eight original `record_baseline` examples plus:
- `ai-train-v2-record_baseline-02`
- `ai-train-v2-record_baseline-04`
- `ai-train-v3-record_baseline-02`

used `before_after` despite describing baseline acquisition or stability checks before an intervention. Changed those methods to `trend_check`. Also changed `ai-train-v2-record_baseline-03` from `health_check` to `manual_review` because its scenario is conflicting/missing measurement records, not runtime health.

### 4. Task/metric and verification alignment

- `ai-train-compare_forecast-02`: clarified the prompt and metric as `activity_mean`.
- `ai-train-compare_forecast-03`: named `task_success_rate` explicitly in the prompt.
- `ai-train-compare_forecast-04`: named `activity_mean` explicitly and aligned the metric.
- `ai-train-compare_forecast-05`: named `task_success_rate` explicitly.
- `ai-train-compare_forecast-07`: corrected the metric from `task_success_rate` to `active_nodes`, matching the requested active-node comparison.
- `ai-train-compare_forecast-08`: named `task_success_rate` explicitly.
- `ai-train-v2-compare_forecast-01`: increased minimum observations to two for a before/after comparison.
- `ai-train-v2-compare_forecast-03`: changed verification from `health_check` to `manual_review` because metric definitions are incomparable.
- `ai-train-v2-compare_forecast-04`: changed verification to `health_check` for the runtime failure context.
- `ai-train-v3-compare_forecast-04`: changed verification to `trend_check` because repeated cycles are required to assess stability.
- `ai-train-v2-inspect_ecosystem_balance-02`: changed verification from `health_check` to `manual_review` for incomplete ecosystem snapshots.
- `ai-train-v2-inspect_ecosystem_balance-03`: changed verification from `before_after` to `trend_check` for a single post-reset change.
- `ai-train-v3-inspect_low_activity_nodes-04`: changed `before_after` to `trend_check` because the scenario starts with a single unconfirmed zero reading.
- `ai-train-v3-summarize_cycle-02`: changed `before_after` to `manual_review` because actual post-cycle measurements are absent.
- `ai-train-v3-summarize_cycle-04`: changed `trend_check` to `manual_review` because the case summarizes one cycle's task dispositions, not a multi-cycle metric trend.

## Generation holdout findings and corrections

- `gen-eval-v1-015`: clarified that the forecast/fact discrepancy refers to `activity_mean`, matching the target metric.
- `gen-eval-v1-023`: changed verification from `before_after` to `manual_review`; the prompt explicitly says post-cycle measurements never arrived, so a before/after measurement cannot yet be performed.

The earlier `gen-eval-v1-007` numeric-target correction remains in place.

## Regression tests added

- Every positive `test_safe_signal` training target must have an explicit permission term and a recorded baseline in its prompt.
- `record_baseline` targets must not use intervention-style `before_after` verification.
- Selected `compare_forecast` cases must name and match the metric they compare.
- Signal abstention/risk and missing-result verification are checked for consistency.
- Generation holdout tests require an explicit metric in case 015 and manual review in case 023.
- Existing numeric-target tests continue to reject unsupported numeric outcomes.

## Disposition and remaining limitations

The corrections remove identified contradictions and make action preconditions more explicit. The examples remain synthetic and AI-authored. The audit does not prove that the model will obey the preconditions; the trusted supervisor remains mandatory.

This pass does not establish real-world generalization, calibrated confidence, or production readiness. It is a retrospective GPT semantic audit, not a blind model-output review. The 200-row classification holdout has not been fully reviewed case by case in this report. Actual baseline/post-SFT model-output review will happen only after a real Colab run produces the blind packets.
