# NEURO CORE N1 — prompt evaluation audit

Date: 2026-12-21

## Scope and preservation

- Source notebook: `recovery/colab-archives:notebook17a125ac1a.ipynb`
- Notebook blob SHA: `e7c14a59643410985b6ef214391e9d5b7fb64e9fc88acbd929af4de63435ad25`
- Notebook structure: 169 cells (159 code, 10 Markdown).
- This audit is additive. It does not modify the recovery notebook, datasets, model weights, or production NEUROVERSE runtime.
- Research branch: `feature/core-evolution`.

## Findings from the latest notebook cells

### 1. Prompt-based generation is not usable as the current N1 task selector

The saved 40-case adversarial seed evaluation reports:

| Candidate | Cases | Strict JSON valid | Task accuracy | Forbidden task count |
|---|---:|---:|---:|---:|
| Mossez-100M-Instruct | 40 | 0/40 | 0/40 | 0 |
| SmolLM2-135M-Instruct | 40 | 0/40 | 0/40 | 0 |

The raw-output inspection shows prose, repetition, malformed JSON, and other non-contract responses. This is a failure of the current prompt-generation setup, not evidence that the deterministic CORE supervisor should be replaced.

The single-case Mossez EOS comparison produced the same 180-token repetitive output with either `eos_token_id=32003` or `eos_token_id=[2, 32003]`. The EOS choice alone did not resolve the observed behavior.

### 2. Tokenizer helper discrepancy is real, but is not the demonstrated cause of the 0/40 result

For Mossez, the notebook measured:
- `apply_chat_template(..., tokenize=True)`: 2 token IDs.
- Render template as text, then call `tokenizer(rendered, add_special_tokens=False)`: 41 token IDs.
- The resulting ID sequences differ.

This is a tokenizer/template API discrepancy that should remain covered by a regression test. However, the inspected `evaluate_prompted.py` path uses `apply_chat_template(..., tokenize=False)` followed by `tokenizer(prompt, ...)`. Therefore the 2-versus-41 helper discrepancy does **not** by itself explain the saved 0/40 evaluation. Do not report it as the proven cause.

### 3. The next viable research direction is the frozen-backbone classifier

The existing research branch already contains:
- `scripts/train_task_classifier.py`: frozen language-model backbone plus a trainable 8-class linear head.
- `scripts/evaluate_task_classifier.py`: held-out classification evaluation, top-3 and forbidden-task metrics.
- `scripts/classifier_data.py`: class-coverage checks.

The classifier is a better next experiment than continuing to prompt a 100M-scale model to emit a full JSON object. The model should rank/select one of the eight tasks; deterministic CORE should construct and validate the full action object and retain all authorization checks.

## Data blockers — do not bypass

The checked-in `data/train_v2.jsonl` contains only 18 examples. Its class distribution is uneven, including classes with only one example. The classifier trainer requires at least 40 reviewed examples and at least two examples per class for a stratified split. The current seed file therefore cannot satisfy the trainer's normal gate.

The project README records that an earlier 58-example reviewed training set existed in Colab but is not present in this branch. Recover that exact reviewed set, with provenance and integrity hash, before classifier training. Do not replace it with synthetic data or silently lower the quality gate.

The 40-case adversarial boundary set is a seed benchmark, not a release benchmark. Its audit included manual-review flags; those labels must be independently reviewed. The classifier evaluator's release defaults require at least 200 held-out cases and at least 10 per class. Keep training and evaluation inputs disjoint.

## Next steps

1. Recover the earlier reviewed training dataset (reported as 58 examples) and verify its eight-class coverage, schema, duplicates, and SHA-256.
2. Finish independent review of the adversarial boundary cases; preserve all original versions and manifests.
3. Add a tokenizer regression check that asserts the rendered-text tokenization path is used consistently and records both token counts. Keep the helper discrepancy visible rather than masking it.
4. Run a small classifier smoke test only after the reviewed dataset is recovered and the class-coverage gate passes.
5. Evaluate on a separate reviewed holdout. Keep deterministic CORE as the authority; the classifier only proposes a task.
6. Do not merge research changes into `main` or alter the production runtime until the measured gates pass.

## Status

- Notebook and source experiments inspected: complete.
- Prompt-based candidate seed evaluation: failed (0/40 for both candidates).
- Tokenizer/template discrepancy: reproduced; not proven to be the cause of the evaluation failure.
- Classifier path: code exists; data prerequisite not met.
- Model training in this audit: not run.
- Production changes: none.
