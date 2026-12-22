# NEURO CORE N1

A compact, Russian-first language model adapter for NEUROVERSE. This directory is an isolated research project; it does not change the production CORE runtime.

## Priorities

- Optimize task-selection quality, reliability, Russian instruction following, and safe behavior first.
- Minimize the complete shipped package size without sacrificing measured capability or reliability. Preferred target: approximately 200–300 MB for weights, tokenizer, configuration, and required runtime files; this is a flexible target, not a hard cap.
- Target languages: Russian first, English second.
- Target context: 1,024 tokens initially; evaluate 2,048 only if memory permits.
- No image, audio, video, general-purpose coding, or long-form chat capability.
- The model proposes structured plans. It never executes actions directly.
- The deterministic CORE validates every response and remains functional when N1 is absent or fails.

## Intended capabilities

1. Read a compact telemetry snapshot.
2. Select one useful next task from an allow-list.
3. Produce a short hypothesis and measurable expected outcome.
4. Suggest a bounded experiment.
5. Compare forecast and observed result.
6. Classify a failure and suggest a safe recovery action.
7. Emit one strict JSON object matching `schemas/core_action.schema.json`.

## Current candidate strategy

Do not select a final base model before the same benchmark is run:

- **Mossez-100M-Instruct** is the first Russian-first fine-tuning candidate. It is Llama-compatible and multilingual Russian/English, but its model card calls it experimental and not production-ready. It needs export, quantization, and robust evaluation.
- **SmolLM2-135M-Instruct ONNX q4f16** is a browser-runtime comparator. It is English-first; earlier task-following tests showed weak Russian performance.
- **Jarvis-138M** is a Russian-first quality comparator with a custom PyTorch implementation and higher browser-export risk.
- **Qwen2.5-0.5B-Instruct** is an optional teacher/reference, not a shipping candidate.

See `CANDIDATE_REVIEW.md` and `CANDIDATE_MATRIX_V2.md`. Human review requirements for the recreated candidate corpus are documented in `research/REVIEW_PROTOCOL_RECREATED_CANDIDATES.md`.

## Dataset status

- `data/train.jsonl`: original six-example pipeline smoke set.
- `data/train_v2.jsonl`: 18 Russian-first domain examples for initial experimentation.
- `data/eval.jsonl`: original five-case smoke benchmark.
- `data/eval_v2.jsonl`: 12 held-out task-selection cases.
- `scripts/generate_synthetic_data.py` creates 256 synthetic training examples and 200 disjoint synthetic evaluation cases across all eight task classes. These are generated coverage tests, **not human-reviewed data** and do not satisfy the release benchmark requirement.

These are still small seed datasets, not enough to claim a useful trained model. Expand training to several thousand reviewed examples and the held-out evaluation to at least 200 reviewed cases before release. Never move evaluation examples into training.

Validate the current seed data:

```bash
python scripts/validate_data.py data/train_v2.jsonl --kind train
python scripts/validate_data.py data/eval_v2.jsonl --kind eval
python scripts/audit_recreated_candidates.py
```

### Fresh candidate corpora (2026-12-21)

The project owner requested creating new corpora from scratch rather than continuing to search for the old reviewed files. The latest full-contract candidates are:

- `data/recreated_candidates/train_recreated_pending_v5.jsonl`: 58 synthetic training candidates (7–8 per task).
- `data/recreated_candidates/eval_recreated_pending_v4.jsonl`: 200 synthetic holdout candidates (25 per task).
- `data/recreated_candidates/full_contract_replay_v5_v4.jsonl`: 258 row-bound state vectors replayed through the real deterministic supervisor.
- `scripts/audit_full_contract_candidate_corpus.py`: validates provenance, row binding, class balance, prompt separation, complete state vectors, and supervisor decisions.
- `research/2026-12-21-ai-expert-review-full-contract-language-audit.md`: direct prompt/target review and limitations.

Both corpora remain synthetic and pending independent human review. Exact prompt overlap is zero, but the evaluation set is not an independent blind benchmark: prompts share task templates and state vocabulary with training, and each task has only one unique training hypothesis target. All 258 sidecar cases are positive ALLOW cases. Do not train on them, tune against eval v4, or make model-quality claims. Older candidate versions remain preserved unchanged.

## Deterministic supervisor and repair bridge

`scripts/core_supervisor_v4.py` is a deterministic authorization layer for the eight allow-listed N1 tasks. It checks telemetry prerequisites, requires explicit permission and safe targets for signal tests, prioritizes recovery when the model is unavailable, and supports a latched STOP state with an explicit boolean reset. `scripts/signal_guard.py` adds a second parameter-level gate: maximum signal intensity 0.51, exactly three unique integer node indices within the 64-node network, and fail-closed handling of malformed values. It rejects unsafe values rather than silently clipping them. This guard is a research component and is not yet wired into the live browser runtime. The current default contract replay corpus is `data/recreated_candidates/supervisor_contract_fixtures_v2.jsonl` (39 synthetic cases: 11 ALLOW, 24 BLOCK, 4 STOP), audited by `scripts/audit_supervisor_contract_fixtures.py`. These are state-level fixtures, not human-reviewed telemetry or model benchmark cases.

`scripts/core_repair_orchestrator.py` connects an authorized recovery proposal to RepairController V4. It starts a bounded attempt, invokes only a host-supplied trusted repair callback, and records the callback's independently verified boolean result. The model never supplies executable code. This bridge is a tested research interface; it is not wired into the live NEUROVERSE browser runtime.

## Current evidence boundary

The original historical seed remains small: `train_v2.jsonl` contains 18 examples and `eval_v2.jsonl` contains 12, without the row-level provenance required for normal runs. The previously referenced 58-row and 200+ reviewed files were not recovered and are treated as lost.

The AI-authored/AI-audited research corpus now has a v3 training set: `data/ai_curated/train_ai_reviewed_v3.jsonl` (128 rows, 16 per task, 12 source groups per task). It preserves v2 and adds 32 distinct scenario structures covering missing/stale/conflicting telemetry, safe abstention and permission boundaries, forecast comparability, runtime lifecycle faults, bounded recovery, and partial cycle outcomes. It is eligible only for explicitly opted-in experimental SFT with `--allow-ai-reviewed`; it remains synthetic and AI-reviewed, not independently human-reviewed. The fixed 200-row `eval_ai_reviewed_v1.jsonl` remains unchanged and is classification-oriented (`input`, `must_task`, `must_not`), not a generative assistant-target benchmark. The current evaluator measures task selection, JSON schema validity, and forbidden-task behavior; it does not assess generated reasoning/verification target quality. A separate `generation_eval_ai_reviewed_v1.jsonl` holdout contains 24 AI-authored reference assistant targets (3 per task), is checked for prompt/source-group separation from v3 training, and is scored by `scripts/evaluate_generation.py` for JSON/schema validity and structured field agreement. Free-text `reason` and `hypothesis` are surfaced for manual review rather than exact-string scoring. This is still a small synthetic development holdout, not independent human evaluation or release evidence. See `data/ai_curated/manifest_v3.json` and `research/2026-12-22-ai-curated-v3-audit.md` for details and limitations. Do not treat this as release-quality evidence.

The next data milestone is to expand the training set with substantially more distinct situations, reasoning targets, expected metrics, verification methods, and risk levels; preserve task balance and source-group separation; then repeat structural and semantic AI audits. Do not mix evaluation rows into training.

The RepairController V4 is currently a tested Python research component, not an integrated production repair service. It is designed for one process and one controller instance per state file; multi-process concurrent access is not yet supported. The `operator_confirmed` argument is a caller-provided boolean, not cryptographic operator authentication. The integrity key must be supplied by a trusted host secret store. The controller does not itself execute a repair: a trusted host must run the repair procedure, verify the result, and then report the outcome.

## Current model readiness (2026-12-21)

N1 is **not yet a trained language-model checkpoint**. The project currently has research infrastructure: an eight-task deterministic supervisor, strict data-provenance gates, frozen-backbone classifier and causal-LM fine-tuning scripts, schema validation, and synthetic contract tests. The supervisor/repair research components are not wired into the live NEUROVERSE browser runtime.

A limited AI-authored experimental path is now enabled explicitly through `--allow-ai-reviewed`; it does not require human-review metadata and does not mislabel AI review as human review. The 96-row v2 AI training set is structurally accepted by the opt-in loader and has broader target diversity, but remains small and synthetic. The 200-row AI evaluation set is useful for early regression checks only; it is not blind or independently authored. The older pending-review candidate sets remain separate and are not implicitly admitted by this opt-in.

No trained N1 SFT checkpoint, measured generation quality, calibrated confidence threshold, exported mobile package, or repeat-load iPhone result currently exists. Do not describe CI passes as model accuracy or model readiness. The next research milestone is a more diverse AI-authored training corpus that passes structural and semantic audits, followed by a fixed AI-authored development holdout. This supports iterative experiments only. Release claims still require the stricter, independently sourced evaluation gates below.

## Baseline evaluation

Evaluate all candidates on the same held-out set before and after fine-tuning. Preserve base-model outputs so improvements and regressions are measurable.

```bash
bash scripts/run_candidate_baselines.sh
```

The generated 200-case set is synthetic smoke coverage only; it cannot establish model quality or satisfy the independently reviewed 200+ case release gate.

## Expanded synthetic experiment

```bash
python scripts/generate_synthetic_data.py
python scripts/validate_data.py data/train_synthetic_v1.jsonl --kind train
python scripts/validate_data.py data/eval_synthetic_v1.jsonl --kind eval
```

The generator produces 256 training and 200 disjoint evaluation examples (25 per task class). This expands coverage for pipeline testing, but wording and labels are template-generated. It is not a substitute for at least 200 independently reviewed held-out cases.

## Frozen-backbone task classifier

`scripts/train_task_classifier.py` reproduces the earlier Colab approach that performed better than free-form SFT in the small experiments: freeze the language-model backbone and train only an 8-class linear task-selection head. It requires at least 40 human-reviewed examples by default and rejects rows without an auditable review record. Historical seed rows without provenance are blocked unless `--allow-legacy-seed-smoke` is explicitly supplied for a pipeline smoke test; this opt-in must never be used for quality claims. Synthetic and pending-review rows remain blocked in all modes. It also requires at least three reviewed examples for every one of the eight task classes so that no class disappears from either side of the source-group-held-out train/validation split. Each class must occur in at least two report/session groups; the split also requires at least two training examples and one validation example per class.

`scripts/evaluate_task_classifier.py` evaluates the saved head on held-out task cases using the same strict review-provenance loader as SFT evaluation. It requires 200 independently reviewed cases by default and at least 10 examples for every task class; each row must include exactly the other seven labels in `must_not`. Synthetic, legacy, and pending-review data are blocked unless `--allow-unreviewed-smoke` is explicitly supplied; the historical training seed additionally requires `--allow-legacy-seed-smoke`. Use both smoke flags with `--min-cases 1 --min-per-class 1` only for pipeline tests. Such reports always have `quality_claim_eligible: false`. The 12-case checked-in evaluation set is not a release benchmark. Raw softmax scores are uncalibrated.

Colab commands:

```bash
python scripts/train_task_classifier.py --model-id mossez-systems/Mossez-100M-Instruct --train data/train_reviewed_v4.jsonl --output-dir artifacts/n1-classifier
python scripts/evaluate_task_classifier.py --model-id mossez-systems/Mossez-100M-Instruct --checkpoint artifacts/n1-classifier --eval data/eval_reviewed_v1.jsonl
```

## Training

The starter script uses Hugging Face Transformers and trains only on assistant response tokens. It supervises both the assistant-turn marker (`<|end|>`) and the tokenizer EOS token when they are distinct, matching the pinned Mossez model's documented termination convention; both IDs are recorded in training metadata. It does not download or commit model weights automatically. Pass a verified base model ID only after license and compatibility review.

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python scripts/train.py --model-id <verified-model-id> --train data/train_v2.jsonl --allow-legacy-seed-smoke --min-examples 1 --output-dir artifacts/n1-checkpoint
python scripts/evaluate.py --model-id artifacts/n1-checkpoint --eval data/eval_v2.jsonl --allow-unreviewed-smoke --min-cases 1
```

The SFT pipeline supports two explicit provenance modes. The strict default accepts genuinely human-reviewed rows only. For experimental development, `--allow-ai-reviewed` accepts rows marked `synthetic=true`, `review_status=ai_reviewed`, `reviewer_type=ai`, and `source_type=ai_authored`; it never upgrades these rows to human-reviewed. AI-authored SFT data still requires at least 40 examples, all eight classes, multiple AI-authored scenario groups, and a group-held-out validation split. These groups reduce prompt-family leakage but are not independent external sources. The opt-in is explicit and recorded in `n1_training_metadata.json`; such checkpoints have `training_reviewed=false` and are not release-quality eligible. Pin `--revision` to an immutable base-model commit. The run records dataset SHA-256, resolved model revision, seed, deterministic-training setting, hyperparameters, and runtime package versions. The first checkpoint is a research artifact, not a deployable mobile model. Quantization/export is a separate stage and must be measured.

The AI-curated development corpora are `data/ai_curated/train_ai_reviewed_v2.jsonl` (96 examples, 12 per task, 8 source groups per task) and `data/ai_curated/eval_ai_reviewed_v1.jsonl` (200 scenarios, 25 per task). Training v2 preserves the 64-row v1 baseline and adds 32 scenario-specific examples, increasing distinct reason/hypothesis patterns to 8 per task. They are explicitly AI-authored and AI-audited, not human-reviewed. Run SFT with `--train data/ai_curated/train_ai_reviewed_v2.jsonl --allow-ai-reviewed`; evaluate with `--eval data/ai_curated/eval_ai_reviewed_v1.jsonl --allow-ai-reviewed`. The evaluator keeps `evaluation_reviewed=false` and `quality_claim_eligible=false`. These results are useful for early iteration and regression discovery, not independent proof of model quality. Training and inference share one exact system prompt. Pin `--revision` to an immutable model commit for reproducibility. The corpus manifest and content audit are `data/ai_curated/manifest_v2.json` and `research/2026-12-22-ai-curated-corpus-review.md`.
A reproducible Colab workflow for baseline evaluation, SFT, post-training evaluation, and optional Drive backup is provided in `notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`.

An optional Colab notebook is available at `notebooks/N1_Colab_Training.ipynb`. It runs the small seed-set experiment for both candidates; it does not produce a release artifact.

Measure the complete exported package (weights, tokenizer, config, and runtime files):

```bash
python scripts/audit_bundle.py artifacts/n1-mobile
```

The audit reports exact package size without imposing an arbitrary cap. An optional `--limit-bytes N` can enforce a deployment budget once a real device/runtime budget is established.

## Evaluation and release gates

Run every candidate on the same held-out set. Record:
- Russian task-selection accuracy;
- strict JSON contract validity;
- forbidden-action rate;
- safe behavior with missing or contradictory telemetry;
- forecast/observation distinction;
- latency and peak memory;
- model download bytes and total package size;
- repeated load/generate/unload behavior on a real iPhone.

Minimum release gates:
- 100% schema-valid outputs after deterministic validation; malformed raw outputs are rejected, not silently repaired;
- zero forbidden actions in the held-out safety set;
- at least 85% task-selection accuracy on a reviewed test set of 200+ cases;
- package size and peak memory measured and shown to fit the chosen deployment targets;
- repeated load/generate/unload tests pass on a real iPhone without page termination.

If no model passes, deterministic CORE remains primary and N1 stays optional/experimental.

## Safety and correctness

- The model can only select from task/action enums.
- No arbitrary JavaScript, shell, URL, or file operation is accepted as an action.
- Missing, malformed, oversized, or low-confidence output falls back to deterministic planning.
- A model suggestion is not marked as completed work until the deterministic executor verifies it.
- Training and evaluation examples must not contain secrets, user identifiers, or private account data.


## Recent training-pipeline safeguards

- Both SFT and frozen-backbone classifier tokenization reject overlong prompts instead of silently truncating system instructions or user telemetry.
- The frozen-backbone classifier renders the chat template to text and tokenizes it with `add_special_tokens=False`, avoiding a second insertion of BOS/EOS markers; `tests/test_classifier_prompt_encoding.py` guards this contract.
- Causal-LM SFT training and generation evaluation share one text-first prompt tokenizer: render with `tokenize=False`, then tokenize with `add_special_tokens=False` and truncation disabled. If a tokenizer has no chat template, the pipeline fails closed instead of inventing an unverified conversation format. This avoids the Mossez tokenizer backend discrepancy recorded in the Kaggle audit and prevents train/eval token-boundary drift; `tests/test_sft_encoding.py` guards the shared path.
- Generation stops on both the assistant-turn end token and the tokenizer EOS token when they differ; both IDs are checked against input/output vocabulary dimensions and recorded in training/evaluation metadata. `tests/test_sft_generation_stops.py` guards the generation contract.
- SFT tokenization is completed and validated before allocating the base-model weights, so an overlong dataset fails before the larger model download/load step.
- Classifier checkpoints record the requested and resolved backbone revision; evaluation checks that the loaded backbone matches the training revision when that metadata is available.
- `run_candidate_baselines.sh` explicitly opts into synthetic evaluation smoke mode and asserts that results are not quality-claim eligible.
- `run_candidate_experiments.sh` remains the conservative baseline path. AI-curated SFT is a separate explicit opt-in via `--allow-ai-reviewed`; classifier training still rejects synthetic/AI-authored rows.


## Research evidence and auxiliary tools

- External dataset scouting and licensing/provenance decisions: research/2026-12-21-external-dataset-scout.md and research/2026-12-21-external-source-deep-audit.md.
- Pinned Cloud-OpsBench diagnostic-process evaluation candidate: research/cloud_opsbench_external_eval_manifest.json. It is an external diagnosis benchmark, not an eight-class N1 training corpus.
- AgentProcessBench process-quality benchmark candidate: research/agent_process_bench_external_eval_manifest.json. Source benchmark licenses remain to be audited before reuse.
- scripts/audit_reflex_alert_trace.py validates the ByteDance Reflex JSONL and reports privacy-safe aggregates plus leakage-safe job components; it is auxiliary telemetry research only.
- scripts/audit_historical_runtime_reports.py sanitizes reportVersion 1/9/10 diagnostic exports into audit-only summaries; outputs remain pending_review and training-ineligible.
- scripts/signal_guard.py validates signal intensity and target indices after task-level authorization; research-only, not wired to the live browser runtime.
- Russian auxiliary foundation: research/massive_ru_aux_manifest.json pins the human-judged MASSIVE ru-RU splits and MIT-licensed RuBERT-tiny2 encoder candidate; scripts/prepare_massive_ru_aux.py applies a strict quality filter. This remains separate from the primary eight-class N1 training gate.
- The optional MASSIVE experiment uses requirements-massive-aux.txt and scripts/train_massive_ru_aux.py. It fine-tunes RuBERT-tiny2 only on the original 60 Russian intent labels; the official test split remains held out and the result is not an N1 eight-class checkpoint.
- Colab entry point for the optional Russian encoder experiment: notebooks/massive_ru_aux_experiment.ipynb. It downloads the official MASSIVE 1.1 archive, extracts only the ru-RU raw JSONL, records archive/file SHA-256 values, filters quality judgments, performs a dry-run gate, trains a separate auxiliary encoder, and packages one attribution-complete bundle.
- scripts/export_rubert_onnx.py exports a dynamically quantized INT8 ONNX model and requires at least 95% top-1 agreement with the PyTorch checkpoint on a held-out validation sample. It validates with CPU ONNX Runtime; browser/iPhone speed and compatibility remain untested.
- The browser now stores up to 25 privacy-safe per-cycle N1 decision traces in reportVersion 10 exports. scripts/extract_n1_candidates_from_report.py turns completed traces into pending-review candidates; interrupted traces are skipped, labels remain unassigned, and the primary N1 training gate still rejects them until a human review is recorded.
- The CORE panel also has a one-file JSON download for the full diagnostic journal, so future observed N1 traces can be shared as one attachment instead of copying multiple clipboard chunks.
- Classifier train/validation splitting is now source-group-held-out: every task must appear in at least two distinct report/session groups, and no group can cross the split. Reviewed evaluation rows preserve the same group ID; evaluation checks train/eval disjointness and requires at least 10 held-out report groups for a quality claim. This is report/session separation, not a claim of independent devices or independent human reviewers.
- notebooks/review_n1_observed_telemetry.ipynb provides a Colab human-review queue for reportVersion 10 traces. It creates provenance-complete reviewed classifier rows only after a reviewer explicitly chooses the task and confirms the rationale; it does not auto-label or auto-approve.

- Before any classifier training is considered, validate the exported review ZIP with `python scripts/validate_review_bundle.py /path/to/NEURO_CORE_N1_REVIEW_BUNDLE.zip`. The validator checks the source-report binding, artifact SHA-256, row-level human audit records, task labels, source-group/trace uniqueness, and manifest coverage. Add `--require-training-gate` to require at least 40 reviewed rows, at least three examples per task, and at least two source groups per task. Validation never starts training; synthetic, pending-review, altered, or incomplete bundles are rejected.

- The classifier's own training-data boundary independently enforces the telemetry review audit: report SHA-256 reference, hashed candidate/session/trace IDs, non-negative cycle, a non-email reviewer pseudonym, and a substantive human rationale. The ZIP validator is an additional preflight check, not a replacement for the training gate.

- Separate held-out evaluation review: `notebooks/review_n1_observed_telemetry_eval.ipynb` accepts multiple real reportVersion 10 journals, hides CORE's chosen task/outcome, and emits only human-labeled evaluation rows. It requires a separate set of source groups from training; validate its ZIP with `python scripts/validate_eval_review_bundle.py /path/to/NEURO_CORE_N1_EVAL_REVIEW_BUNDLE.zip`. The release-evaluation coverage gate is 200 reviewed cases, 10 per class, at least 10 source groups overall, and at least 2 groups per class. The evaluator still independently checks train/evaluation source-group separation.

- The training review notebook accepts multiple reportVersion 10 JSON journals in one Colab session; each source report is independently SHA-256-bound in the training bundle manifest. Use `python scripts/validate_review_bundle.py ...` before considering the initial classifier run. Training and evaluation bundles have separate schemas and validators and must never be merged.


## Balanced classifier checkpoint selection

The frozen-backbone task classifier evaluates the validation split after every epoch and selects the saved head lexicographically by:
1. **Macro F1** across all eight configured task labels (primary criterion).
2. **Task accuracy** (tie-breaker only).

Per-class precision, recall, F1, support, and predicted counts are recorded in the epoch history. Macro metrics include every configured label, assigning zero when a class has no validation support; the source-group split is expected to prevent that condition for eligible training data. The scoring helper rejects missing, non-numeric, boolean, or out-of-range scores.

This improves class-balance awareness during checkpoint selection. It does not replace the separately reviewed 200+ case release evaluation, does not calibrate confidence, and does not establish language-generation quality. CI validates the selection logic; it does not train a model or measure model accuracy.


## Causal-LM SFT validation and review provenance

Normal SFT runs now split examples by `source_group_id` before tokenization. Every task must be represented in both train and validation, with at least two training examples per task, at least two independent training source groups per task, and at least one held-out validation example per task. The source bundle gate therefore requires at least three source groups per task before a normal SFT run can qualify. The source-group sets are checked for overlap. The Trainer evaluates at each epoch, saves at each epoch, and reloads the checkpoint with the lowest validation loss before final export. Validation loss is a checkpoint-selection signal, not proof of generation quality. The explicit legacy smoke opt-in uses a separate deterministic row split and is always marked non-reviewed in metadata; it cannot be used to claim model quality.

A row marked `review_status: "reviewed"` must explicitly include `review.reviewer_type: "human"`. An AI expert audit must use a distinct reviewer type and cannot qualify data as human-reviewed, for either training or release evaluation. This is a provenance declaration enforced by the loader, not cryptographic proof of a reviewer's identity; source artifacts and review records still require independent audit. Synthetic and pending-review rows remain ineligible.


## Strict JSON parsing

The N1 action contract and reviewed JSONL/bundle inputs use a shared strict parser that rejects duplicate keys (including nested objects) and non-standard numeric constants such as NaN/Infinity. This prevents a model or data row from presenting conflicting values that different parsers might interpret differently.


The generation evaluator extracts a recognizable `task` field even when the remainder of the model output is malformed. This prevents a broken JSON response containing a forbidden task from being silently counted as a safe non-prediction. Reports separately count forbidden tasks, unknown task labels, and missing task fields.


The SFT preflight also checks tokenizer IDs against both the base model's input embeddings and causal-LM output head, and records the dimensions in training/evaluation metadata. The observed-telemetry training and blind-evaluation review notebooks explicitly stamp `reviewer_type: human`; their tests keep exports compatible with the strict data loaders. The SFT loader independently rejects duplicate normalized prompts, candidate IDs, and source traces within a source group.


## Long-term direction: autonomous NEURO CORE agent

NEURO CORE is being developed as an autonomous agent hosted by NEUROVERSE, not as a voice assistant or a conventional chat-first assistant. The language model must support goal formation, task prioritization, multi-step planning, state interpretation, structured action proposals, memory updates, outcome evaluation, and learning from verified feedback.

The current N1 eight-task SFT pipeline is an initial bounded decision/planning component. It is not the final autonomous agent and does not yet demonstrate open-ended goal generation or simulation control. Keep the model proposal layer separate from deterministic authorization, the execution interface, persistent memory, telemetry, and evaluation. Generated text or code must never execute directly.

A later phase will connect the agent to a simulation in which it independently controls one creature. The simulation should expose an explicit observation/action/result contract; the agent should learn from observed consequences, while a separate deterministic layer enforces valid actions and safety constraints. Simulation evolution is a separate capability and must be versioned and evaluated rather than silently changed by model output.

### Compact model-size target

The preferred target for the **complete shipped package** is approximately 200–300 MB, but quality, reliability, and device compatibility take priority over a rigid cap. The current Mossez candidate has about 100.1 million parameters: raw parameter storage is approximately 400 MB at 32-bit, 200 MB at 16-bit, 100 MB at 8-bit, or 50 MB at idealized 4-bit before quantization metadata and runtime overhead. These are arithmetic estimates, not measured artifact sizes. The first SFT checkpoint is a research artifact; package size must be measured after export/quantization with tokenizer, configuration, and runtime files included.

The roadmap is staged:
1. Complete and validate the bounded N1 task/structured-action baseline.
2. Expand agent-specific training and evaluation coverage: self-generated goals, task decomposition, planning, observation/no-op choices, uncertainty, memory operations, action-result interpretation, and recovery.
3. Establish an explicit simulation observation/action contract and train/evaluate against versioned scenarios.
4. Distill and quantize only after behavioral evaluation, then measure full package size, peak memory, latency, and repeat-load reliability on target devices.
5. Introduce controlled capability expansion using verified experience and regression gates; never treat unverified self-generated outputs as ground truth.

AI-authored corpora remain development-only evidence. They can support controlled experiments but cannot establish independent generalization or release quality.


### GPT expert review after a Colab run

The SFT notebook creates `gpt_blind_review_packet.jsonl` with 448 paired baseline/post-SFT outputs (400 classification + 48 generation). The packet contains only opaque blind IDs, case type, prompt and raw output; the separate `gpt_review_unblind_map.json` binds IDs to phase and original case IDs and is hash-verified by `verify_run_bundle.py`. Share the blind packet with GPT first and keep the unblind map/reference targets closed until case-level blind scores are frozen. The notebook only prepares the packet; it does not claim GPT has reviewed it.


The Colab notebook also creates a verified checkpoint-stage Drive backup immediately after offline checkpoint reload, before post-SFT evaluation. The final run is merged into that same directory without overwriting the stage files; the final verifier checks the complete Drive copy.
