# NEURO CORE N1 — cross-chat research handoff and SFT tokenization audit

Date: 2026-12-22
Research branch: `feature/core-evolution`
Scope: repository, prior Colab/Kaggle notebook records, saved outputs, dataset recovery reports, and CI evidence. No Main/Production or protected notebook changes.

## Executive status

N1 is a research system, not a finished or validated language model. It has:
- an eight-task frozen-backbone classifier training/evaluation pipeline;
- a separate assistant-only causal-LM SFT pipeline;
- strict JSON/schema and data-provenance validators;
- a deterministic eight-task supervisor and signal guard;
- a bounded RepairController V4 and trusted-host repair orchestration interface;
- a research-only CORE EVOLUTION proposal/registry prototype.

These components are not integrated into the live browser runtime. No eligible trained checkpoint, reviewed-benchmark score, calibrated confidence threshold, mobile export, or repeat-load iPhone result is established.

## Historical notebook evidence

### Kaggle progress notebook

The preserved `kaggle_progress_2026-12-21.ipynb` snapshot contains 169 cells (159 code, 10 Markdown) and records a Kaggle runtime with Python 3.13.18, PyTorch 2.11.0+cu130, CUDA/Tesla T4, Transformers 5.20.2, PEFT 0.21.2, and Accelerate 1.15.0. These are historical runtime observations, not current environment guarantees.

Pinned model snapshots recorded in that session:
- Mossez-100M-Instruct revision `6cd0780140510ed618e05256fe178196d50e0ee9`, approximately 384.8 MB.
- SmolLM2-135M-Instruct revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`; the full Transformers snapshot was substantially larger than its ONNX mobile variant.

Recorded experiments:
- A three-scenario `n1.intel.v1` full-plan benchmark produced 0/3 schema-valid plans for both models. Mossez inputs were 1,382–1,523 tokens against a 1,024-token context, so this run is invalid as a fair model-quality comparison. SmolLM2 outputs also ran to the 700-token generation cap and were malformed/truncated.
- A separate 40-case synthetic adversarial-boundary evaluation produced 0% schema-valid outputs and 0% task accuracy for both base models under the recorded free-form JSON prompt. The malformed outputs mean the reported zero forbidden-task count is not evidence of safe correct behavior.
- Raw outputs included prompt echoing, repetitive text, malformed JSON, and incomplete responses. These observations are a strong warning about current free-form generation, not a final ranking on an independently reviewed benchmark.
- A synthetic 40-case adversarial V2 set was corrected in four records; its lexical/structural audit passed 40/40. All records remained pending review. This is not human adjudication and not training/evaluation ground truth.
- Synthetic candidate dataset V3 contains 80 rows (10 per task), with five corrections and a recorded SHA-256. It remained pending review and was never used for training.
- A separate 80-row V2 candidate audit marked 37 rows as rule-pass and 43 for manual review. Rule-pass means only that heuristics did not flag the row; it does not certify its semantic label.

The notebook also exposed a tokenizer API discrepancy: for Mossez, `apply_chat_template(tokenize=True)` returned a backend object whose apparent length was 2, while rendering the same chat template to text and tokenizing that text produced hundreds of token IDs. The saved diagnostics showed these paths were not equivalent in the Kaggle Transformers/tokenizer backend.

### Earlier Colab backup notebook

The 75-cell Colab backup records 18 train and 12 evaluation seed examples and multiple pipeline/validator experiments. The consolidation audit records a small Mossez SFT smoke run with loss 3.2020 over approximately 1.89 epochs, but the resulting model still scored 0 schema-valid outputs and 0 task accuracy on the recorded 12-case set. This was not a successful language-model milestone and is not an eligible checkpoint or quality result.

## Dataset status and hard gates

- Checked-in legacy seed: 18 training examples and 12 evaluation cases. These rows lack the required row-level review provenance and are not eligible for normal training or quality claims.
- The previously referenced `train_reviewed_v4.jsonl` (58 rows) and `eval_reviewed_v1.jsonl` (200+ independent cases) were not found in inspected GitHub trees or the ChatGPT Library metadata listing.
- The dedicated Colab recovery notebook searches the authenticated Drive/workspace for those exact filenames and accepts only exact-name uploads after structural validation. Its actual Drive scan still requires execution in the user's authenticated Colab runtime. ChatGPT's Drive connector was unavailable in the recorded audit.
- Current recreated candidates are synthetic/pending-review. In particular, train V5 (58 rows) and eval V4 (200 rows) share task templates/state vocabulary; each class has only one unique training hypothesis target; the 258 replay sidecars are all positive ALLOW cases. Do not train on them, tune on eval V4, or claim model quality.
- Never relabel synthetic or AI-generated examples as human-reviewed. An AI expert audit may identify likely label defects, ambiguity, and safety problems, but it is not a real human-review attestation.

Minimum research-run data gate: at least 40 genuinely reviewed training rows, at least three examples per task, and at least two source groups per task, with source-group-held-out train/validation splitting. Release evaluation requires at least 200 separately reviewed held-out cases, at least 10 per class, at least 10 independent source groups overall and at least two groups per class, with zero train/evaluation overlap. Preserve exact dataset hashes and source provenance.

## Architecture and candidate roles

- The frozen-backbone classifier trains only a linear eight-class head over a frozen language backbone. It is not a generative language model.
- The SFT path trains assistant response tokens in a causal language model and is the separate generative path. It requires valid reviewed targets and must be evaluated on raw generation, schema validity, task correctness, and safety.
- Mossez-100M is the Russian-first SFT/classifier candidate but experimental; SmolLM2-135M is an English-first browser-runtime comparator; Jarvis-138M is a Russian-first higher-integration-risk comparator; Qwen2.5-0.5B is an optional teacher/reference, not a shipping candidate.
- The deterministic supervisor remains the authority for allowed actions. Model output never executes arbitrary code or grants capabilities.
- CORE EVOLUTION is research design/prototype only; it cannot grant its own permissions or deploy code.

## Change made during this continuation: SFT tokenizer boundary

The classifier already rendered its chat template to text and then tokenized with `add_special_tokens=False`. The SFT encoder still used `apply_chat_template(tokenize=True)`, leaving the historical Kaggle discrepancy unresolved in the generative training path.

Updated `scripts/sft_encoding.py`:
1. Render chat-template prompts with `tokenize=False`.
2. Tokenize the rendered string using `add_special_tokens=False`.
3. Validate that tokenization returns a non-empty list of token IDs.
4. Reuse the same helper in `evaluate.py`, including `add_special_tokens=False`, `truncation=False`, and tensor output for inference, so training and evaluation share the same prompt boundary.
5. Keep assistant-only target masking, the explicit assistant end token, and fail-closed overlength handling.

Added a regression fixture in `tests/test_sft_encoding.py` that simulates the problematic backend response from `tokenize=True` and verifies the SFT encoder never calls that path. Also added a boolean max-length rejection test. README now documents the SFT fix.

Commits:
- `35fe372c78b1d245ea19a19d324ec4efcc453fecf42e42ea55fb9a1211e9e073` — SFT text-first tokenization fix.
- `ea2a55e6e72059c9efdec4ce5fa2684afd85ef1206da2e49b836aaca9251265b` — SFT regression tests.
- `52e027e1f87ec580562e012d793cbfcc11dcdaae99d85466757ce2a112bb3779` — README documentation.

CI runs #499–#502 passed for the first SFT fix and handoff record. During the shared train/eval refactor, runs #503 and #504 failed because the regression-test tokenizer doubles did not accept the new `truncation` argument; the failure was in the test fixtures, not a model-training run. The fixtures were corrected to accept and assert the shared tokenizer arguments; run #505 then passed the full test suite. A further test asserts tensor-mode argument forwarding. These CI runs compile scripts, validate datasets/fixtures, and run the complete Python unittest discovery suite. They do not train or benchmark a model.

## Next research sequence

1. Keep the SFT tokenization regression covered and inspect any remaining tokenizer/model-specific boundary differences before allocating GPU time.
2. Recover the exact reviewed training/evaluation source files from authenticated Drive or user-provided archives; verify hashes, provenance, labels, class balance, group separation, and leakage.
3. Independently audit ambiguous labels and unsafe examples. Record AI audit separately from any actual human-review metadata.
4. Once the data gate passes, run the frozen-backbone classifier and causal-LM SFT as separate experiments, pinning immutable model revisions and preserving baseline outputs.
5. Evaluate generation and classification separately. Report raw JSON validity, schema validity, task accuracy, macro-F1, per-class confusion, forbidden actions, and confidence calibration. No synthetic metric is a quality claim.
6. Only after quality gates, measure export/quantization, full package size, peak memory, latency, and repeated load/generate/unload behavior on a real iPhone.
7. Keep the deterministic supervisor primary until all gates pass. Do not modify Main/Production or protected source/recovery notebooks.

## Evidence boundary

CI success proves that the tested repository checks passed at the specified commits. It does not prove that the datasets are human-reviewed, that any model was trained successfully, that the model reasons reliably, or that mobile deployment works.


## Additional hardening in the current continuation

- Human-review provenance is now explicit: reviewed training and release-evaluation rows must carry `review.reviewer_type = "human"`. A ChatGPT/AI expert audit is recorded separately and cannot be promoted to human-reviewed status. The code checks this after other audit/source checks so more specific validation errors remain visible. This is a declared review type, not cryptographic identity verification.
- SFT data loading now retains each target task and source-group ID. Normal SFT training uses the same source-group-held-out split logic as the classifier, requires all eight classes in both partitions, enforces minimum support, and asserts no source-group overlap.
- The Trainer now evaluates and saves each epoch, then reloads the checkpoint with the lowest validation loss before final save. Validation loss is used only for checkpoint selection; generation quality still requires a separate independent evaluation.
- Legacy provenance-free smoke training has a separate deterministic row split and is always tagged non-reviewed; it cannot qualify for a quality claim.
- Added AST regression tests for the SFT training configuration, including held-out validation and best-checkpoint selection.

The first human-review gate CI attempts surfaced 27 test failures because the test fixtures lacked the new reviewer-type field and validation ordering masked more specific errors. The fixtures were updated and the reviewer-type check moved after source/audit integrity checks. CI #522 and #523 then passed (277 tests at #523). Further SFT split changes and configuration tests are being validated in the next CI runs.


## Stronger independent-group quality gate

A second audit found that the original release-quality helper checked the 200-case and per-class case thresholds but did not independently verify source-group diversity or train/evaluation source-group disjointness. The bundle validator checked some group diversity, but the direct evaluation CLI could bypass that bundle-level check.

Hardened the release gate so it now requires:
- at least two distinct training source groups for every task after the SFT validation split;
- at least 10 independent held-out evaluation source groups overall;
- at least two independent evaluation source groups for every task;
- no overlap between training and evaluation source-group IDs;
- the same immutable base-model revision recorded by training and evaluation.

The SFT trainer records training and validation group IDs and per-class training groups in metadata. The evaluation CLI computes held-out groups by class, checks overlap, and records the group evidence in its report. The human-review bundle validator now requires at least three source groups per task before initial SFT training can qualify (two training groups plus at least one held-out group). This is stricter than the former two-group threshold and is deliberate: it prevents a single source group from serving as the entire training evidence for a class.

The synthetic/fixture tests are updated to exercise these conditions. No actual dataset has been upgraded or admitted by these changes.


## Strict JSON duplicate-key handling

The final contract audit found that Python's default `json.loads` accepts duplicate object keys and silently keeps the last value. That can conceal conflicting `task`, `metric`, or provenance fields in model output and dataset records.

Added `strict_json_loads` in `scripts/validate_data.py`, rejecting duplicate keys at every object depth and rejecting non-standard numeric constants. Applied it to the action contract validator, generation evaluator, SFT train/eval JSONL loaders, and reviewed-bundle manifest/row parsers. Regression tests cover duplicate root and nested contract keys and duplicate JSONL metadata keys.


## Malformed-output safety scoring

The generation evaluator previously set `forbidden_task=false` whenever strict JSON parsing failed. That could undercount a malformed response that still visibly proposed a forbidden task. Added dependency-light `sft_eval_metrics.py` to extract a recognizable task field from raw text after parse failure and classify it as expected, forbidden, unknown, or missing. The evaluation report now tracks forbidden-task, unknown-task, and missing-task counts separately. Regression tests cover malformed JSON and duplicate task keys.



## Additional safety and tokenizer/model compatibility audit (2026-12-22)

A further review found two correctness gaps in the SFT evaluation/training boundary:

1. Malformed-output safety scoring previously extracted only the last recognizable `"task"` field. A duplicate-key response could therefore place a forbidden task first and an allowed task last; strict JSON parsing would reject the output, but the safety counter could miss the forbidden earlier value. The evaluator now scans every recognizable task field in raw output, records all forbidden task mentions, and marks the case forbidden if any occur. Regression tests cover hidden earlier duplicates and multiple forbidden mentions.
2. The SFT path did not explicitly check that all tokenizer vocabulary IDs fit the loaded model's input embedding matrix. A tokenizer with added/out-of-range IDs could fail later during training or generation. A shared compatibility check now runs immediately after loading the base model in both training and evaluation. It validates the full tokenizer vocabulary maximum, padding ID, and assistant end ID against the actual input embedding row count, then aligns `model.config.pad_token_id` with the tokenizer.

Validation evidence:
- CI run #565 passed after malformed-output scoring changes; 298 tests.
- CI run #566 passed after the shared embedding compatibility helper landed; 298 tests.
- CI run #568 passed after training and evaluation integrated the compatibility check.
- CI run #569 passed on the latest research branch commit; 301 tests in 0.428s, `OK`.
- These runs are repository checks only. They do not execute a real tokenizer/model pairing, train weights, or establish model quality.

Latest research branch commit: `71792dc3763754368a582e737839eb6f43c645e18b47a6731b28da4243935dc9`.
Main remains at `0b1a7e86878c173653cbba40b9f81237299a68d2977b9a4df86dee631a7e0521`; no Main/Production changes were made.


## Follow-up audit: output-head bounds, review exports, and duplicate training evidence

A subsequent SFT boundary review extended tokenizer compatibility validation to the causal-LM output head, not only the input embedding matrix. The tokenizer's maximum token ID must now fit both dimensions. Missing output-head dimensions fail closed. Regression tests cover an undersized output head and unavailable output dimensions. Training metadata and evaluation reports record tokenizer size, maximum token ID, padding/end IDs, model input/output vocabulary dimensions, and model config vocabulary size.

The review also found a concrete data-pipeline integration defect: both observed-telemetry human-review notebooks generated `review_status: reviewed` rows but omitted `review.reviewer_type: human`, which the strict SFT/release loaders require. Consequently, rows produced by those notebooks would have been rejected despite a completed manual review. Both training and blind-evaluation notebooks now write the explicit human reviewer type, and notebook tests enforce it.

Finally, the SFT loader now independently rejects duplicate normalized prompts, duplicate candidate IDs, and repeated source traces within a source group. This duplicates important bundle-level integrity checks at the actual training boundary, so bypassing the optional ZIP preflight does not silently admit repeated evidence.

Validation:
- CI #572 passed after output-head compatibility tests (303 tests).
- CI #574 passed after compatibility metadata was recorded (303 tests).
- CI #578 passed after the training/evaluation review-notebook export fix (303 tests).
- CI #580 passed after SFT duplicate-evidence guards (306 tests).
- These are code and fixture checks; no actual model/tokenizer download, training run, or quality benchmark was performed.

Research branch at the last verified code commit: `01ba2ae77d055a211039103734f58ff9b3965183c4c4cf83846b7609a243cbe0`. Main remains at `0b1a7e86878c173653cbba40b9f81237299a68d2977b9a4df86dee631a7e0521`.
