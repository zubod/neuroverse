# NEURO CORE N1 — AI-curated SFT corpus v3 audit

Date: 2026-12-22  
Branch: `feature/core-evolution`  
Provenance: AI-authored and AI-audited; this is not independent human validation.

## Change

Created `data/ai_curated/train_ai_reviewed_v3.jsonl` by preserving all 96 v2 rows and adding 32 new scenario structures (four per each of eight tasks), for 128 total rows (16 per task).

The new examples cover:
- missing or stale telemetry and incompatible timestamps;
- unknown values versus measured zero, transient threshold crossings, and duplicate identifiers;
- safe signal testing with explicit permission, fresh baseline, bounded targets/intensity, and abstention when any precondition fails;
- asynchronous ecosystem counters and missing target ranges;
- forecast comparison with mismatched cohorts, uncertainty intervals, and insufficient observations;
- intermittent WebGPU initialization, disposed-engine lifecycle, memory spikes, and stale runtime health;
- bounded recovery, uncertain action completion, and rejection of destructive recovery without verified backups;
- partial cycles, missing measurements, conflicting status records, and supervisor-denied actions.

## Static validation and separation

The corpus is intended to pass the existing strict assistant-target contract and AI provenance gate. Training uses the existing source-group-aware internal validation split. The new rows use distinct v3 candidate IDs, source references, and source groups.

The fixed 200-row `eval_ai_reviewed_v1.jsonl` remains unchanged and is excluded from training. It is classification-oriented (input/must_task/must_not), not a generative target benchmark.

## Important remaining limitation

The current `scripts/evaluate.py` measures task selection, JSON schema validity, and forbidden-task behavior against the classification holdout. It does not compare generated reason, hypothesis, expected metric/direction/target, verification method, risk, or confidence with reference assistant targets. Therefore the project is **not yet fully ready for an informative Colab SFT experiment** until a separate generative holdout and evaluator are prepared, or the experiment is explicitly limited to a smoke test with no generative-quality conclusions.

No model weights were trained or downloaded. No Colab/GPU session was started. No performance or generalization claim is made.
