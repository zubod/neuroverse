# NEURO CORE — Chat Continuity Log

> Purpose: durable project-and-dialogue handoff record. Read this file before resuming NEURO CORE work in a new chat.
> Branch: `feature/core-evolution` only. Do not edit `main`, Production, or protected original/recovery notebooks.
> Language: Russian.
> Last updated: 2026-12-22 (Europe/Amsterdam context; repository timestamps may be UTC).
>
> **Transcript fidelity:** this is a reconstructed continuity log from the conversation context and retained project notes. Some intermediate messages in this chat were not available verbatim when this file was created. Exact quotations are used only where their text was available; summaries are explicitly labeled. Do not present reconstructed summaries as verbatim quotations.

## 1. User's latest instructions (available verbatim)

1. User: «Что за настоящий корпус и каким путем ты его хочешь восстановить?»
2. User: «Мы с тобой уже пытались их отыскать неоднократно, пришли к выводу что они утрачены! Поэтому тебе нужно будет их заново создать, и в роли человека ты сам лично выступи в их создании»
3. User: «Продолжай работу над языковой моделью нейро Кор . И еще проверка человеком будет выполнятся именно тобой и в конечный результат пойдут именно они, и обучение будет проходить без требований именно человеческой проверки, достаточно твоей в роли человека»
4. User: «И еще создай текстовый документ в который записывай постоянно наш диалог в этом чате, что я тебе пишу и что ты мне присылаешь, чтобы в любой момент мы мог его прочитать и восстановить всю логику нашего диалога, когда создашь его сразу запиши все данные которые помнишь из этого чата. Этот текстовый документ помести на гетхабе название выбери так чтобы ты сам понял потом что это за документ. Продолжай работу над языковой моделью нейро Кор.»

## 2. Important clarification about AI review

The user explicitly authorizes the assistant to create new training examples and perform the review itself, and says a separate human review should not be a prerequisite for experimental training.

Operational interpretation:
- Create original scenario examples, targets, rationales, and audits with AI.
- AI review is allowed to be used as the project's review process for experimental development, according to the user's instruction.
- Do **not** falsely label AI-generated or AI-reviewed records as reviewed by a human. Preserve `reviewer_type: ai`, `source_type: ai_authored`, and `synthetic: true`.
- Distinguish internal AI quality review from independent human validation and from release-grade evaluation. AI-authored train/eval data can support experimental training and regression tests, but metrics on an AI-authored holdout do not prove generalization to real users or independent quality.
- The user has asked to continue autonomously without waiting for approval on ordinary safe and reversible development steps. Preserve safeguards, data provenance, checkpoints, and rollback.

## 3. Project objective and current architecture

NEURO CORE is intended to become a genuine Russian-language generative language model, not merely an eight-class classifier. It should eventually support a local/free/mobile-first runtime without a paid API key.

Current research architecture:
- N1 frozen-backbone eight-task classifier: task selection/classification only; it is **not** a generative language model.
- Separate assistant-only causal-LM supervised fine-tuning (SFT) path: this is the actual generative language-model path.
- Deterministic supervisor and strict output/schema validators remain authoritative for allowed actions.
- Safe bounded repair controller and CORE evolution prototypes exist, but are not evidence of a finished autonomous model.
- The model must not grant itself permissions or execute arbitrary generated code.
- For telemetry tasks, use measured observations; do not fabricate measurements. Invalid or malformed model output must fail closed or use deterministic fallback.
- Long-term target: model-generated reasoning/structured responses, measurable improvement over baseline, robust task generalization, then mobile/runtime integration.

## 4. Data status before the new AI-authored corpus

The previously expected genuine reviewed datasets (including the referenced 58-row training set and 200+ held-out evaluation set) were searched for repeatedly and were not recovered. The user clarified that they are considered lost and should be recreated rather than searched for again.

Historical material:
- Legacy seed: 18 training examples and 12 evaluation examples; insufficient and lacking required row-level review provenance for normal-quality claims.
- Several synthetic candidate sets (including 58/200 and 80-row variants) existed in earlier project work. They must not be silently relabeled as human-reviewed.
- Earlier benchmark attempts with base models produced malformed/truncated outputs and poor schema validity. These are historical negative findings, not proof of final model capability.
- The old browser runtime based on WebLLM/Qwen2.5-0.5B is a separate NEUROVERSE subsystem and must not be confused with the N1 SFT model.

## 5. Work completed in the current conversation before this log

### 5.1 SFT tokenizer/model compatibility
- Extended `neuro-core-n1/scripts/sft_encoding.py` compatibility checks to ensure tokenizer maximum token ID fits both model input embeddings and causal-LM output vocabulary head.
- Fail-closed if output-head dimensions cannot be established.
- Supports checking output dimensions through `num_embeddings`, `out_features`, or `weight.shape[0]`.
- Validates pad and assistant-end IDs.
- Training and evaluation metadata now record tokenizer size, max token ID, pad/end IDs, input/output vocabulary dimensions, and model config vocabulary size.
- Regression tests cover undersized and missing output heads.
- CI runs #572 and #574 passed (303 tests each).

### 5.2 Review-notebook export bug
- Found that both observed-telemetry review notebooks wrote `review_status: reviewed` but omitted `reviewer_type: human`.
- Fixed the exports to explicitly declare human reviewer type when a human actually performs that review.
- Added tests for both notebooks.
- CI #575, #576, #577, #578 passed.

### 5.3 SFT data integrity
- `neuro-core-n1/scripts/sft_data.py` now rejects duplicate normalized prompts, duplicate candidate IDs, and duplicate source trace IDs within the same source group.
- Tests added.
- CI #579–#582 passed; #582 had 306 tests.
- This remains a code/data validation milestone, not a trained-model quality result.

### 5.4 First AI-curated corpora
- Existing first AI-authored set:
  - `neuro-core-n1/data/ai_curated/train_ai_reviewed_v1.jsonl`: 64 rows, 8 per task.
  - `neuro-core-n1/data/ai_curated/eval_ai_reviewed_v1.jsonl`: 200 rows, 25 per task.
- Records declare AI authorship/review, not human review.
- Initial content audit found limited target diversity in v1: only four distinct reason/hypothesis patterns per task and very little variation in verification method/risk.
- The evaluation set is AI-authored by the same general process and is not a blind independent benchmark.
- `--allow-ai-reviewed` is the explicit opt-in for experimental SFT/evaluation using these AI-authored corpora.

## 6. Work completed after the user's instruction to create the corpus

### 6.1 Expanded training corpus v2
Created:
- `neuro-core-n1/data/ai_curated/train_ai_reviewed_v2.jsonl`
- `neuro-core-n1/data/ai_curated/manifest_v2.json`
- `neuro-core-n1/tests/test_ai_curated_corpus_v2.py`
- `neuro-core-n1/research/2026-12-22-ai-curated-corpus-review.md`

Corpus v2:
- 96 training rows, 12 per each of eight tasks.
- Preserves the 64 v1 rows and adds 32 scenario-specific examples.
- Eight distinct source groups per task.
- Distinct reason/hypothesis patterns per task increased from four to eight.
- Train prompts and source groups are checked for disjointness from the 200-row evaluation set.
- Evaluation remains 200 AI-authored scenarios, 25 per task.
- Metadata explicitly marks all examples as synthetic/AI-authored/AI-reviewed, not human-reviewed.
- The AI review checklist considers task fit, prompt sufficiency, safety permission/target constraints, distinction between diagnosis and recovery, expected metric/verification coherence, train/eval separation, and schema conformance.
- The audit is fallible and may share the generator's blind spots.

### 6.2 Safety correction in signal examples
- During content review, found that positive safe-signal examples needed a recorded baseline before the test.
- Corrected the examples to state that the baseline is already recorded, while preserving explicit permission, limited targets, and bounded intensity.
- Added a test to check these preconditions.
- One CI run (#623) failed because the test expected the English word “baseline”; the data used Russian wording (“исходный activity_mean”). The test was corrected to accept that explicit Russian wording.
- Final CI run #624 passed.

### 6.3 Colab SFT notebook
- Updated `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb` to use training corpus v2 and output to `artifacts/ai_curated_v2`.
- During this edit a notebook source-line serialization issue was found and corrected by restoring the original notebook structure before applying changes.
- CI #620 passed after notebook restoration.
- Notebook is a prepared training workflow; it has **not** been run against an actual GPU session in this conversation.

### 6.4 Documentation
- Updated `neuro-core-n1/README.md` to explain AI-curated corpus v2, explicit opt-in, and research-only status.
- Updated `neuro-core-n1/scripts/train.py` warning text to accurately describe the AI-authored experimental path and its limitations.
- Audit note: `neuro-core-n1/research/2026-12-22-ai-curated-corpus-review.md`.

## 7. Latest verified repository state at time this log was created

Repository: `zubod/neuroverse`

Active branch: `feature/core-evolution`

Latest branch HEAD observed:
`affdcc2aac8f13356549710576811685043b9c801600ad0aefc43cc9750583e1`

Latest verified CI:
- Workflow run #624
- Run ID: `50878415189`
- Result: success
- Test output: 324 tests passed
- Link: https://github.com/zubod/neuroverse/actions/runs/50878415189

Main was observed unchanged at:
`0b1a7e86878c173653cbba40b9f81237299a68d2977b9a4df86dee631a7e0521`

At the latest comparison, feature/core-evolution was 760 commits ahead and 0 behind main. Do not infer this count remains current; re-check before future claims.

## 8. What has NOT happened yet

- No SFT training run has been executed on the 96-row v2 corpus in this conversation.
- No trained N1 SFT checkpoint has been validated.
- No real pinned Mossez tokenizer/model compatibility test has been completed here; recent compatibility tests use fixtures/stubs.
- No independent blind benchmark exists.
- No measured generalization, calibrated confidence threshold, mobile export, or repeated-load iPhone result exists for the N1 SFT model.
- Therefore NEURO CORE is not yet a finished or validated language model.
- The Colab notebook requires a real Colab GPU session. The assistant cannot silently access the user's authenticated Colab/Drive runtime.

## 9. Next engineering priorities

1. Re-check branch HEAD and latest CI; verify main remains untouched.
2. Continue content audit of every training record, especially expected metric/direction/target, verification method, risk, and safety preconditions.
3. Expand training corpus beyond 96 examples with genuinely varied contexts, edge cases, no-op/observe decisions, incomplete/conflicting telemetry, recovery preconditions, and safe/blocked action scenarios. Keep eight classes balanced.
4. Keep evaluation corpus fixed and separate. Add more AI-authored development cases only as a distinct version; do not train on the current holdout.
5. Audit the SFT notebook end-to-end: exact corpus path, flags, model/tokenizer revisions, max context handling, generation stop tokens, checkpoint save/reload, and artifact manifest.
6. Verify real pinned Mossez tokenizer/model files in a GPU environment before expensive training.
7. Run a small experimental SFT first, then evaluate strict JSON/schema validity, task correctness, hallucinated metrics, safety violations, and output length. Compare against the untrained base model.
8. Preserve all artifacts, hashes, checkpoints, logs, and rollback points. Keep all changes on `feature/core-evolution`.
9. Only after evidence supports it, increase data/training scale and assess mobile inference.
10. Continue to describe all AI-authored review honestly. AI review is permitted by the user's instruction for experimental work; it is not an independent human attestation.

## 10. Dialogue log maintenance protocol

This file is the continuity anchor. On each future substantial NEURO CORE continuation in this chat:
- Read this file first.
- Append the user's latest instruction/request and a concise, accurate summary of the assistant's reply and work performed.
- Record exact quotations only when available; label summaries as summaries.
- Record file paths, commits, CI run IDs, test counts, dataset versions/hashes, and explicit limitations.
- Do not overwrite prior entries; append dated sections so the project history remains auditable.
- Commit updates to `feature/core-evolution` only.

Important limitation: GitHub cannot be updated in the background merely because a new message appears. The assistant can append the log when actively working in a conversation turn or continuation; no claim of automatic background capture should be made. For a complete verbatim transcript, the exact message text must be available in the active conversation or supplied as an export. This file currently preserves the available dialogue and project logic, with gaps clearly identified.

---
End of initial reconstructed continuity snapshot.
