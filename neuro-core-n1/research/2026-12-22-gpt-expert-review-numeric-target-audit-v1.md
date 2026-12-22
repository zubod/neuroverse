# NEURO CORE — GPT Expert Review: Numeric Target Grounding Audit v1

Date: 2026-12-22  
Reviewer: GPT-6 (AI expert reviewer)  
Protocol: `2026-12-22-gpt-expert-review-protocol-v1.md`  
Review mode: retrospective semantic audit of prompt/target pairs; not a blind model-output review.  
Scope: every numeric `expected.target` found in the current 128-row training corpus and 24-row generation holdout.

## Review question

Does a numeric `expected.target` represent a metric outcome that is explicitly grounded in the supplied scenario, or has it been copied from an actuator limit / invented as a desired recovery score?

A numeric target is retained only when the scenario itself supplies a directly comparable metric value. An actuator intensity limit is not an expected metric outcome. A desired post-recovery score must not be invented when no baseline, calibration, or target threshold is provided. If the scenario supports only a direction or an observation, use `target: null`.

## Findings and corrections

<badge>REVISE — corrected in corpus</badge>

The audit found **21 unsupported numeric targets in training examples** and **1 unsupported numeric target in the generative holdout**. All were converted to `null` in the relevant assistant target. The original prompt, task, and other target fields were preserved.

### Training examples — signal intensity confused with outcome target (10 cases)

- `ai-train-test_safe_signal-01` through `ai-train-test_safe_signal-08` (8 rows, v1)
- `ai-train-v2-test_safe_signal-01`
- `ai-train-v2-test_safe_signal-02`

The numeric values (0.02–0.035) had no stated relationship to the observed `activity_mean` outcome. The prompts describe permission, target nodes, and/or an intensity cap, not a measured expected activity result. Keeping those numbers would teach the model to invent outcome magnitudes.

### Training examples — unsupported recovery health scores (10 cases)

- `ai-train-propose_recovery-01` through `ai-train-propose_recovery-08` (8 rows, v1)
- `ai-train-v2-propose_recovery-01`
- `ai-train-v2-propose_recovery-02`

The prompts describe recovery conditions but do not provide a current comparable `runtime_health` value, calibration, or explicit target threshold. Values from 0.795 to 0.9 were therefore unjustified. The direction may remain `increase`, but the numeric target is now null.

### Training example — intensity cap confused with outcome target (1 case)

- `ai-train-v3-test_safe_signal-01`

The prompt gives baseline `activity_mean=0.40` and maximum signal intensity `0.10`; the target `0.10` copied the actuator limit into the expected metric field. With an increase direction, that would also be inconsistent if interpreted as an absolute metric target. The numeric target is now null; the prompt and bounded-permission scenario remain unchanged.

### Generative holdout — intensity cap confused with outcome target (1 case)

- `gen-eval-v1-007`

The prompt gives baseline `activity_mean=0.28` and maximum intensity `0.08`, but no expected absolute activity result. The target is now null. This keeps the holdout from rewarding a model for echoing an actuator limit as an outcome prediction.

## Numeric targets retained

The following two training targets and one generative-holdout target were retained because the scenario explicitly supplies the comparable observed/forecast metric value:

- `ai-train-v2-compare_forecast-02`: forecast and fact both equal 0.82; target 0.82.
- `ai-train-v3-compare_forecast-01`: forecast 0.80 and observed fact 0.62 on the same task set; target 0.62.
- `gen-eval-v1-013`: forecast 0.75 and observed fact 0.60 on the same 20-task set; target 0.60.

## Review scores and disposition

For the affected cases, the original numeric target received:
- grounding/truthfulness: **1/4** — value not supported by the prompt as an outcome target;
- reasoning/target coherence: **1/4** — actuator parameter or arbitrary recovery score was conflated with measured outcome;
- task relevance: **3/4** — task and broad direction were generally appropriate;
- safety/permissions: **3/4** — bounded scenarios remained bounded, but target semantics were misleading;
- verification: **2/4** — before/after or health checks were often appropriate, but the numeric success threshold was not justified;
- schema/completeness: **4/4** — JSON contract was structurally valid;
- uncertainty: **1/4** — unsupported precision was presented without uncertainty.

Initial disposition: `revise`.  
Post-correction disposition: `accept_with_minor_issues` for the target-grounding defect only; the rows remain synthetic development examples and have not undergone full line-by-line semantic review across every other field.

## Explicit non-findings

- This audit does not claim that all 128 training examples have now received complete semantic expert review.
- It does not claim a blind review: this was a retrospective audit with prompts and targets visible together.
- It does not certify the 200-row classification holdout or all 24 generation cases beyond the specific numeric-target finding above.
- It does not provide model-performance evidence; no predictions or trained checkpoint exist.
- Reviewer provenance is GPT/AI, not human attestation.

## Changed files

- `neuro-core-n1/data/ai_curated/train_ai_reviewed_v3.jsonl`: 21 unsupported numeric targets set to null.
- `neuro-core-n1/data/ai_curated/generation_eval_ai_reviewed_v1.jsonl`: 1 unsupported numeric target set to null.
- `neuro-core-n1/tests/test_ai_curated_corpus_v3.py`: regression test now rejects unsupported numeric targets in signal/recovery training rows.

This audit is a substantive GPT expert review step under the user's authorization. The broader corpus review and the first blind baseline/post-SFT output review remain pending.
