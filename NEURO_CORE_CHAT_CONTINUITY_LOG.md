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


## 11. New dialogue and engineering work — 2026-12-22

### 11.1 User request and assistant response

User's latest request (verbatim):
«И еще создай текстовый документ в который записывай постоянно наш диалог в этом чате, что я тебе пишу и что ты мне присылаешь, чтобы в любой момент мы мог его прочитать и восстановить всю логику нашего диалога, когда создашь его сразу запиши все данные которые помнишь из этого чата. Этот текстовый документ помести на гетхабе название выбери так чтобы ты сам понял потом что это за документ. Продолжай работу над языковой моделью нейро Кор.»

Assistant response summary:
- Created this file, `NEURO_CORE_CHAT_CONTINUITY_LOG.md`, at repository root on `feature/core-evolution`.
- Explained that exact verbatim recovery is only possible for messages whose full text is available; unavailable intermediate messages are recorded as summaries, not fabricated quotations.
- Explained that the file can be updated during active continuation turns but cannot be updated in the background without an active tool-enabled turn.
- Confirmed that the file is intended as the continuity anchor for future chats.

### 11.2 SFT generation stop-token audit

Found a potential generation termination defect:
- The evaluator passed only the assistant-turn end token as `eos_token_id`.
- Some tokenizers have a distinct `eos_token_id`; overriding generation's EOS with only the assistant-turn marker could allow generation to continue until the token limit rather than stopping at the model's EOS.
- Added `generation_stop_token_ids(tokenizer)` in `scripts/sft_encoding.py`. It returns unique assistant-end and tokenizer EOS IDs, validates their type, and includes both when distinct.
- Model/tokenizer compatibility validation now also checks the tokenizer EOS ID against input embeddings and output vocabulary dimensions.
- `scripts/evaluate.py` now passes both valid stop IDs to `model.generate` and records them in evaluation metadata.
- `scripts/train.py` records the same stop-token list in training metadata.
- Added unit tests for distinct IDs, duplicate IDs, invalid IDs, compatibility bounds, evaluator call wiring, and metadata recording.

CI:
- #625 / run ID `50879278554`: success.
- #626 / run ID `50879285413`: success.
- #627 / run ID `50879313025`: success.
- #628 / run ID `50879320811`: success, 328 tests.
- #629 / run ID `50879429774`: success, 332 tests.
- #632 / run ID `50879670155`: success, 333 tests.

### 11.3 Fail-closed chat-template behavior

The SFT prompt renderer previously invented a generic `<|system|>/<|user|>/<|assistant|>` conversation format when a tokenizer had no `chat_template`. That is not safe to assume compatible with a real base model.

Changed behavior:
- `render_prompt()` now raises a clear error if `tokenizer.chat_template` is absent, rather than silently inventing an unverified template.
- Tests now use an explicit test chat template and verify the missing-template failure.
- Updated the prompt-mask test to calculate the prompt boundary from the tokenizer's actual rendered template, rather than assuming a generic fallback string.
- README documents both fail-closed behavior and dual stop-token handling.

CI history:
- #630 / run ID `50879549701`: failed because the old unit test assumed the removed generic fallback.
- #631 / run ID `50879556666`: same test expectation failure (333 tests ran; one failed).
- The test was corrected to derive prompt length from `tokenize_prompt()`.
- #632 / run ID `50879670155`: passed, 333 tests.
- #633 / run ID `50879741329`: passed, 333 tests.
- The two failed runs were test expectation mismatches introduced by the stricter renderer; no production/main code was changed. The corrected test and final runs pass.

### 11.4 Current repository state after these changes

- Branch: `feature/core-evolution`.
- Latest observed HEAD: `4b8d48c8c676d7c33d825bc45ce3fd867d89401679c2de1b8b2a8db028c0b537`.
- Main remains: `0b1a7e86878c173653cbba40b9f81237299a68d2977b9a4df86dee631a7e0521`.
- Latest comparison: feature branch 770 commits ahead, 0 behind main.
- Latest verified CI: #633, run ID `50879741329`, success, 333 tests.
- Link: https://github.com/zubod/neuroverse/actions/runs/50879741329

### 11.5 Remaining SFT audit observations

- The v2 corpus is balanced: 96 train rows (12/task), 200 evaluation rows (25/task), 96 unique normalized train prompts, 200 unique normalized evaluation prompts, zero prompt overlap, zero source-group overlap.
- This is a structural audit only. AI-authored train/eval data is not independent external evidence.
- The v2 training examples still reuse a small set of broad expected-metric patterns in some tasks. The 96-row set is a first experimental corpus, not yet a broad language dataset. Further expansion should increase diversity in expected metrics/targets, verification methods, telemetry states, and no-op/blocked scenarios without inventing measured outcomes.
- The real Mossez tokenizer/model pair still must be loaded at its pinned revision in Colab or another suitable runtime. CI fixture tests cannot prove actual tokenizer/template compatibility.
- The Colab notebook has not yet been executed and no SFT checkpoint has been trained in this chat.

### 11.6 Next actions

1. Read this continuity file before any new chat continuation.
2. Continue semantic review and expansion of AI-authored training data; preserve honest provenance.
3. Confirm the pinned Mossez tokenizer has a chat template and both stop tokens behave correctly in the actual model.
4. Execute the prepared GPU notebook only after those checks; record baseline, training, and post-SFT metrics and artifact hashes.
5. Keep all commits on `feature/core-evolution`; verify main remains untouched.


## 12. New dialogue and engineering work — 2026-12-22 (continuation)

### 12.1 User request (verbatim)

«Продолжай работу над языковой моделью нейро Кор . И не забывай вести запись сообщений из этого чата в [**NEURO_CORE_CHAT_CONTINUITY_LOG.md**](https://github.com/zubod/neuroverse/blob/feature/core-evolution/NEURO_CORE_CHAT_CONTINUITY_LOG.md?utm_source=chatgpt.com)»

Assistant response summary:
- Confirmed continuation on `feature/core-evolution`, after reading this continuity log first.
- Reaffirmed that `main` and Production remain untouched.
- Explained that the next gate is verification of the actual pinned base model/tokenizer before any GPU training run.

### 12.2 Model card / SFT termination audit

Reviewed the pinned Mossez candidate's public model documentation and the local SFT encoding path.

Public model card states:
- Mossez-100M-Instruct has 100,098,048 parameters, a 1,024-token context window, and a 32,007-token vocabulary.
- The tokenizer adds role/FIM tokens including the assistant-turn marker at ID 32,003.
- Its documented generation example stops on both tokenizer EOS and assistant-turn marker.
- The model card describes the model as experimental, with weak instruction following and known termination/repetition problems; it is not production-ready.
- The model card's training-lineage description says assistant termination and final EOS were both supervised.

Important implementation finding:
- Existing N1 SFT generation already stopped on both assistant-turn marker and tokenizer EOS.
- But `encode_example()` supervised only the assistant-turn marker at the end of each answer. If EOS is a distinct token, it was not included in the target sequence. This was inconsistent with the documented termination convention and meant the fine-tuning target did not explicitly teach both endings.

### 12.3 Corrective code changes

Updated on `feature/core-evolution`:
- `neuro-core-n1/scripts/sft_encoding.py`
  - Added `assistant_target_stop_token_ids(tokenizer)`.
  - Assistant target encoding now appends both distinct assistant-turn and EOS stop IDs, deduplicating if they are the same.
  - Fails if the passed assistant-end ID is not in the tokenizer's validated stop-ID set.
- `neuro-core-n1/tests/test_sft_encoding.py`
  - Added tests that both IDs are supervised in order when distinct.
  - Added test that identical IDs are not duplicated.
  - Added test that training target stop IDs match generation stop IDs.
- `neuro-core-n1/scripts/train.py`
  - Training metadata now records `assistant_target_stop_token_ids` separately.
- `neuro-core-n1/README.md`
  - Documents dual termination-token supervision and metadata.

Commits:
- `90fa361b414734669e6d047bfc43e21f20467d87ca5968edcc3711e3f4018c12` — dual stop-token target supervision.
- `9a05efa98dcbf5987acdfcf2294d20b5d56e5617ca4ebbdf45ac5551aa63587d` — regression tests.
- `51d393a5fbfc315354a8ebe72c828122a31deae1425a8dc81a8020111ab5e167` — training metadata.
- `88f3bc62cee10c913e2d198acea12b562a35ed7c627b29d59f0a615b6e80ce2b` — README documentation.

CI:
- Workflow run #636, ID `50880590118`, passed.
- 336 Python unit tests passed.
- Link: https://github.com/zubod/neuroverse/actions/runs/50880590118
- The tested code commit is `51d393a5fbfc315354a8ebe72c828122a31deae1425a8dc81a8020111ab5e167`; the subsequent README-only commit does not alter runtime code.

### 12.4 Current branch / safety state

- Repository: `zubod/neuroverse`.
- Branch remains `feature/core-evolution`.
- Latest comparison observed after code work: feature branch 771 commits ahead of `main`, 0 behind.
- `main` base SHA remains `0b1a7e86878c173653cbba40b9f81237299a68d2977b9a4df86dee631a7e0521`.
- No writes were made to `main`, Production, or original/recovery notebooks.

### 12.5 Remaining verification and limitations

- Public model card documentation supports the 1,024 context / 32,007 vocabulary / dual termination behavior, but the exact pinned revision `6cd0780140510ed618e05256fe178196d50e0ee9` has not yet been loaded in a real runtime during this chat.
- The prepared Colab notebook still has not been run on a GPU here.
- No SFT checkpoint has been trained or validated.
- Unit tests validate encoding behavior with fixtures; they do not prove the actual downloaded tokenizer's template, token IDs, model dimensions, or generation behavior.
- Next: verify the exact pinned tokenizer/model revision and hashes in Colab or another real runtime; confirm template, EOS and assistant-end IDs, vocabulary dimensions, tied embeddings, context limit; then run baseline evaluation and only then a small SFT experiment. Preserve artifacts and compare before/after metrics.

---


## 13. New dialogue and engineering work — 2026-12-22 (pinned-model preflight)

### 13.1 User request (verbatim)

«Продолжай работу над языковой моделью нейро Кор . И не забывай вести запись сообщений из этого чата в [**NEURO_CORE_CHAT_CONTINUITY_LOG.md**](https://github.com/zubod/neuroverse/blob/feature/core-evolution/NEURO_CORE_CHAT_CONTINUITY_LOG.md?utm_source=chatgpt.com)»

Assistant response summary:
- Confirmed work continues on `feature/core-evolution`; `main`, Production, and original/recovery notebooks remain out of scope.
- Set the next gate as verification of the exact pinned Mossez model/tokenizer before any SFT run.
- Re-read this continuity log and inspected the current SFT code, notebook, tests, and CI workflow.

### 13.2 Current repository state checked

- Repository: `zubod/neuroverse`.
- Branch: `feature/core-evolution`.
- Latest code commit before this session's changes: `c4ead2ff66dd45211ea24e6f3c3c0df32a3b645e2b811b52d31d3f9fa21ebca1`.
- Compared `main` to `feature/core-evolution`: 776 commits ahead, 0 behind.
- Main SHA remains `0b1a7e86878c173653cbba40b9f81237299a68d2977b9a4df86dee631a7e0521`.
- No writes to `main`, Production, or original/recovery notebooks.

### 13.3 Pinned model documentation audit

Reviewed the public Mossez model card at https://huggingface.co/mossez-systems/Mossez-100M-Instruct (web evidence: `turn657717search0`, `turn890043search0`).

Documented properties relevant to the preflight:
- 100,098,048 parameters; Llama-compatible decoder-only model.
- 12 layers, hidden size 768, 12 query heads / 4 KV heads, intermediate size 2,048.
- Context length 1,024; vocabulary 32,007.
- Tied input/output embeddings.
- Assistant-turn marker `<|end|>` has token ID 32,003; generation should stop on both this marker and tokenizer EOS.
- Model card publishes tokenizer.json SHA-256 `e9551d84b9947f741763bf815a2d5f6bfcc47a3b67c73fcbf386223e8ed969be`.
- Model is explicitly experimental and has weak instruction-following, repetition and termination problems; it is not production-ready or a safety layer.

Important evidence boundary:
- The public model card documents the candidate properties, but this session did not download/load the exact pinned revision `6cd0780140510ed618e05256fe178196d50e0ee9` in a real Python/GPU runtime.
- The model card is not proof that the pinned revision in the notebook matches every current card detail. The new notebook preflight is designed to fail closed if the actual pinned files differ.
- No baseline, SFT training, checkpoint, or model-quality result was produced in this session.

### 13.4 Colab notebook preflight added

Updated `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`:
- Added a pre-training preflight for exact pinned model/tokenizer revision `6cd0780140510ed618e05256fe178196d50e0ee9`.
- Checks presence of the real tokenizer chat template.
- Checks vocabulary size 32,007, maximum token ID 32,006, and `<|end|>` ID 32,003.
- Checks EOS and pad IDs are present and that EOS differs from assistant-end.
- Downloads the pinned `tokenizer.json` and checks its SHA-256 against the model-card value.
- Loads the pinned model on CPU and checks resolved commit, vocabulary size, 1,024 context, tied-embedding config, exact embedding shapes (32,007 × 768), and actual input/output weight pointer identity.
- Exercises the actual system/user chat template before baseline or training.
- Releases the preflight model and clears CUDA cache if applicable before later notebook stages.
- Existing GPU-only gate remains; no training is started automatically by this code edit.

Updated `neuro-core-n1/tests/test_ai_curated_notebook.py` to assert that the preflight guards remain present. The notebook's code cells are also syntax-compiled by the existing test.

Commits:
- `2c51baf9a63dd7763e4922b4df45f8edf2e2975b0e8f2a2dc7b2435a738e8cd8` — add pinned Mossez model/tokenizer preflight.
- `3840ae4f9f1bac44de0a18186ae3882084eadf0cf7ab0a0ff8aab089a3cc94ad` — test the preflight guards.

### 13.5 CI status at log update

- GitHub Actions run #638, ID `50881303027`, completed with `conclusion=success` for notebook commit `2c51baf9...`.
- All workflow steps passed, including Python compilation, dataset validations, supervisor fixtures, and the full unit suite: 336 tests passed (`Ran 336 tests ... OK`).
- Run URL: https://github.com/zubod/neuroverse/actions/runs/50881303027
- This CI run validates notebook structure and code-cell syntax plus repository tests; it does not execute the Colab preflight against Hugging Face weights or run GPU training.

### 13.6 Next actions

1. Confirm final conclusion and test count for CI run #638.
2. Latest safety check: `feature/core-evolution` is 779 commits ahead of `main`, 0 behind; main SHA remains `0b1a7e86878c173653cbba40b9f81237299a68d2977b9a4df86dee631a7e0521`.
3. In an actual Colab GPU runtime, run the new pinned-model preflight first. If any expected revision, tokenizer hash, template, vocabulary, context, or embedding assertion fails, stop and investigate; do not bypass the guard.
4. Only after preflight passes, run the fixed 200-case AI-authored development baseline. Record the resolved model/tokenizer revision, dataset hashes, outputs, and metrics.
5. Then, if baseline completes, run the small 96-row AI-authored SFT experiment, reload the saved checkpoint, evaluate on the same holdout, and preserve the complete artifact bundle and independent Drive backup.
6. Continue to label the corpus AI-authored/AI-audited and all results research-only. Do not equate CI success with model quality.


---

## 14. Dialogue checkpoint — 2026-12-22 (Colab execution planning and pause)

### 14.1 User messages (verbatim)

«Много времени займет работа в колаб?»

«Хорошо сохрани этот чат и запомни всю логику продолжим завтра»

### 14.2 Assistant guidance and agreed execution sequence

- Estimated a first end-to-end Colab session at approximately 35–115 minutes, depending on GPU availability, model download/startup, runtime throughput, and artifact backup time. This is a planning estimate, not a measured benchmark or guarantee.
- Indicative breakdown:
  - GPU runtime startup and pinned model/tokenizer preflight: 5–15 minutes.
  - Baseline evaluation on 200 AI-authored development cases: 5–20 minutes.
  - Small SFT run on 96 AI-authored examples: 15–45 minutes.
  - Checkpoint reload and post-training evaluation: 5–20 minutes.
  - Artifact integrity checks and backup: 5–15 minutes.
- Recommended reserving about two hours, with execution gated in order: preflight first; baseline only if preflight passes; SFT only after baseline completes; then reload, post-evaluation, and verified backup.
- Colab disconnection resilience should be supported by checkpointed stages and durable artifact storage; do not assume the runtime will remain connected.
- No Colab cell was executed in this dialogue. No model weights were downloaded, no baseline was measured, and no SFT checkpoint was trained. The times above remain estimates only.

### 14.3 Pause and next-session handoff

- User asked to preserve this dialogue and its full NEURO CORE logic and continue tomorrow (2026-12-23).
- Memory context was updated for continuity. This repository log is the durable project-side record of the exchange.
- Resume by rereading this log and checking the latest `feature/core-evolution` HEAD before making changes.
- Continue the static end-to-end notebook audit: preflight → baseline → SFT → checkpoint reload/post-evaluation → Drive backup and artifact manifest. Fix only demonstrated defects on `feature/core-evolution`.
- Do not modify `main`, Production, or original/recovery notebooks. Preserve AI-authored/AI-reviewed provenance and research-only status. Do not claim training or model quality until actual Colab runtime outputs exist.


## 15. Main-branch preservation — 2026-12-22

### 15.1 User request (verbatim)

«Еще сохрани весь прогресс в основную ветку чтобы не потерять»

### 15.2 Preservation and merge

- Compared `main` with `feature/core-evolution`: feature contained 781 commits ahead and 0 behind; the common ancestor was the then-current main SHA `0b1a7e86878c173653cbba40b9f81237299a68d2977b9a4df86dee631a7e0521`.
- Created a rollback branch before the merge: `backup/main-before-core-sync-2026-12-22`, pointing to the original main SHA above.
- Opened PR #10, “Сохранить прогресс NEURO CORE в main”, from `feature/core-evolution` to `main`. GitHub reported the PR mergeable.
- Merged PR #10 using a merge commit (preserving the feature branch history). Merge commit: `c19478c16da592868c86b58ebb27430c9a33568ce2912457122665bab2d18ea9`.
- PR URL: https://github.com/zubod/neuroverse/pull/10
- Main now contains the complete 781-commit feature history. The feature branch remains available and is one merge commit behind main; no feature work was discarded.
- The rollback branch remains available and must not be deleted.

### 15.3 Verification and deployment caveat

- Verified after merge: comparing `main` to `feature/core-evolution` reports 0 commits ahead on feature and 1 commit behind (the merge commit only); no file differences were reported.
- The last observed Vercel status on the feature head was failure with target URL indicating a Vercel build-rate limit (`upgradeToPro=build-rate-limit`). This is not a Python test failure, but a successful Vercel Preview/Production build has not been confirmed by this merge action.
- GitHub Actions run #638 previously passed with 336 tests. It validates repository tests and notebook code structure/syntax, not actual Colab GPU preflight, baseline evaluation, or SFT training.
- No Colab runtime was executed; no trained SFT checkpoint or measured model-quality result exists yet.
- The merge changes `main`; if Vercel is configured to deploy from `main`, this may trigger a Production deployment. Verify deployment status separately before claiming Production is updated.

### 15.4 Resume point

- Continue development on `feature/core-evolution` and preserve the rollback branch.
- If the branch needs to include the merge commit before new development, fast-forward it to `main` after confirming the tree is identical; do not force-push.
- Continue the static notebook audit, then use Colab for pinned-model preflight → 200-case development baseline → 96-example experimental SFT → checkpoint reload/post-evaluation → verified artifact and Drive backup.
- Maintain AI-authored/AI-reviewed provenance and research-only status. Do not claim model training or quality until runtime evidence is available.


## 16. Dialogue and engineering checkpoint — 2026-12-22 (continued model preparation)

### 16.1 User messages (verbatim)

«Продолжай работу над языковой моделью нейро Кор . И не забывай вести запись сообщений из этого чата в [NEURO_CORE_CHAT_CONTINUITY_LOG.md]»

«Обучение  в колабн проделаем позже»

### 16.2 Assistant response and execution constraint

- Confirmed that Colab training will not be started in this session. Continue repository-side engineering, static review, tests, and preparation only.
- Re-read this continuity log and inspected the current pinned-model SFT notebook, evaluation script, training script, tokenizer compatibility helpers, notebook tests, and the corpus audit.
- No Colab GPU runtime, Hugging Face model download, baseline evaluation, or SFT training was executed in this session.

### 16.3 Notebook audit finding and correction

Found a concrete artifact-safety gap in the previous notebook:
- Baseline and checkpoint paths were fixed (`artifacts/ai_curated_v2/...`), so rerunning could reuse or overwrite earlier artifacts.
- The Drive backup was attempted inside a broad exception handler and reported a skip rather than failing visibly.
- Backup contents were not independently checked against recorded file hashes.

Updated `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb` on `feature/core-evolution`:
- Every run now gets a UTC microsecond-unique directory under `artifacts/ai_curated_runs/<RUN_ID>`, created with `exist_ok=False`.
- Copies both exact corpus files and the notebook into the run directory and writes a run context with repository commit, pinned model revision, corpus hashes, counts, and provenance.
- Baseline, SFT checkpoint, and post-SFT evaluation are isolated inside that run directory; existing output paths are checked before use.
- Writes a run manifest containing SHA-256 and byte size for every input/artifact file, plus baseline and post-SFT metrics.
- Google Drive backup is now a separate explicit cell; it refuses to overwrite an existing run folder and verifies every copied file's size and SHA-256 plus the manifest hash.
- Removed the silent broad-exception backup behavior: Drive errors now remain visible, while the local run directory is preserved for retry.

Added regression assertions to `neuro-core-n1/tests/test_ai_curated_notebook.py` for unique run paths, no-overwrite behavior, manifest creation, hash verification, and visible Drive failures.

### 16.4 Evidence boundary and next steps

- This was a static code/notebook edit only. The Colab cells have not been executed.
- Existing evidence before this edit: CI run #638 passed with 336 tests. A new CI run must verify the latest notebook/test commits before reporting the new test result.
- Continue static audit for notebook variable flow, output paths, checkpoint reload, training metadata, evaluation stop-token behavior, and backup coverage.
- Keep all changes on `feature/core-evolution`; do not directly modify `main`, Production, or original/recovery notebooks.
- The user explicitly deferred Colab training until later. Do not ask them to start it now or imply that a model has been trained.


### 16.5 Reproducibility bundle strengthened

A second static-audit pass tightened the run bundle:
- Copies the exact `scripts/`, `schemas/`, and `requirements.txt` used for the run into the per-run source archive before evaluation/training.
- Adds explicit checks that SFT metadata reports the pinned base-model revision, the same assistant-end/EOS stop-token IDs as preflight, the exact training-corpus SHA-256, and 96 training rows.
- Adds post-evaluation checks that the fixed evaluation corpus hash matches the run context and that the evaluation remains explicitly AI-reviewed/research-only.
- Added matching notebook regression assertions.
- These edits are still static preparation only; no Colab cells have been executed.


### 16.6 CI and branch state after the changes

- CI run #640 for notebook commit `327ef75b...`: success.
- CI run #641 for initial notebook-test commit `e6f5b959...`: success.
- CI run #642 for source-bundle notebook commit `d4374d3a...`: success.
- CI run #643 for the latest regression-test commit `b64da526...`: success; the complete Python unit suite reported **338 tests passed**.
- Latest CI URL: https://github.com/zubod/neuroverse/actions/runs/50964400986
- The latest log-only commit follows the tested code/test commit; no code changed after the commit validated by run #643.
- Compared branches before synchronization: `feature/core-evolution` is 7 commits ahead and 2 behind `main`. The tree differences are the continuity-log additions and the SFT notebook/test updates; the two main-only commits are log-history changes. Do not force-push or rewrite either branch.
- The rollback branch created before the earlier main sync remains part of the preservation plan and must not be deleted.
- Next preservation step: open a normal PR from `feature/core-evolution` to `main`, verify GitHub reports it mergeable, and merge without force-push so the tested SFT preparation and dialogue record are retained in main as well.


### 16.7 Preservation in main

- Opened PR #11 from `feature/core-evolution` to `main`: https://github.com/zubod/neuroverse/pull/11.
- The initial PR graph reported a conflict because the two branches independently contained the same earlier section-15 log addition. To preserve both histories without force-push, created a two-parent merge commit with the verified feature tree, then updated the feature ref using an expected-SHA fast-forward.
- After reconciliation, GitHub comparison reported `feature/core-evolution` ahead of `main` by 9 commits and 0 behind, with no remaining branch conflict.
- PR #11 was merged successfully with merge commit `9c8293ad7bf9fe8595b463651f85fe89a39301c52c17ef0c6959d4b31d9c0701`.
- Fast-forwarded `feature/core-evolution` to that merge commit; the branch trees were identical immediately after the merge.
- Verified that rollback branch `backup/main-before-core-sync-2026-12-22` is still present.
- The SFT notebook, regression tests, and continuity log additions are now preserved in `main`. No force-push was used.
- This merge does not imply a Vercel deployment succeeded, and it does not imply that Colab training was run.


## 17. Continued model pipeline audit — 2026-12-22

### 17.1 User instruction

«Продолжай работу над языковой моделью нейро Кор . И не забывай вести запись сообщений из этого чата в [NEURO_CORE_CHAT_CONTINUITY_LOG.md]»

### 17.2 Audit finding and changes

- Re-read the current continuity log and inspected the complete Colab notebook flow, evaluation output contract, SFT training metadata, tokenizer compatibility helpers, and notebook regression tests.
- Found that the notebook validated post-SFT provenance but did not fail closed on all corresponding baseline evaluation fields before training.
- Updated the baseline stage to assert: requested and resolved model revision equal the pinned immutable commit; evaluation SHA-256 equals the exact run-context eval corpus; exactly 200 cases were evaluated; provenance is explicitly AI-reviewed and not human-reviewed; quality claims remain ineligible; model context limit and generation stop IDs match the pinned preflight.
- Baseline result metadata is now printed as a compact audit summary only after all assertions pass. A mismatch stops the notebook before SFT starts.
- Fixed the notebook test's source aggregation separator to use actual newlines.
- Added a regression test that checks all baseline gates and confirms they occur before the SFT training cell.

### 17.3 Execution boundary

- Static repository edits only. No Colab runtime, model download, baseline inference, or SFT training was started.
- Next: verify the new notebook/test code through GitHub Actions, then continue auditing checkpoint reload, evaluation result semantics, artifact manifests, and exact dependency reproducibility.


### 17.4 Critical SFT split-accounting defect corrected

- During the deeper train/evaluation audit, compared the notebook's post-training assertions with the actual metadata semantics in `scripts/train.py`.
- `training_examples` is the number of examples remaining in the training partition after the group-aware train/validation split; it is not the full corpus size. The notebook incorrectly asserted that this field must equal 96, which would stop a valid SFT run after training.
- Corrected the gate to require `total_reviewed_examples == 96`, positive training and validation partition sizes, and `training_examples + validation_examples == 96`.
- Added a regression test that explicitly rejects the old incorrect assertion.
- This was caught by static cross-file inspection before any Colab execution; no GPU time or model run was wasted.


### 17.5 Corpus provenance archived per run

- Extended the per-run reproducibility bundle to include the exact `data/ai_curated/manifest_v2.json` and the dated corpus review report `research/2026-12-22-ai-curated-corpus-review.md`, in addition to the raw train/eval JSONL files, scripts, schemas, requirements, and notebook.
- Added notebook regression assertions for both provenance documents. This makes later interpretation of AI-authored/AI-audited data limitations travel with each training artifact rather than relying only on repository history.


### 17.6 CI verification and preservation checkpoint

- CI run #647 validated the split-accounting correction and reported 340 Python tests passed: https://github.com/zubod/neuroverse/actions/runs/50966854383
- CI run #648 validated the notebook with per-run corpus manifest/research-report archiving and reported 340 Python tests passed: https://github.com/zubod/neuroverse/actions/runs/50966930323
- The latest notebook code/test commit validated by #648 is `12d86153bf8efe9b728419370b5f8b9247006c6ce61199fd5d3d6caaa6226731`; the current subsequent commit changes only this continuity log.
- Before preservation, `feature/core-evolution` is 9 commits ahead of `main`, 0 behind. The code diff is limited to the SFT notebook and its regression tests; the remaining difference is this dialogue/engineering log.
- Next preservation action: merge these reviewed changes to `main` through a normal PR, without force-push. Colab training remains deferred and unexecuted.


### 17.7 Preservation in main

- Opened PR #13: https://github.com/zubod/neuroverse/pull/13.
- PR #13 merged successfully with merge commit `03030a87208167627968306c7d3d8f7610e57434ade931d6860dfa4eec248f37`.
- Fast-forwarded `feature/core-evolution` to the merge commit using an expected-SHA update; no force-push was used.
- Verified GitHub comparison reports `main` and `feature/core-evolution` identical (0 ahead, 0 behind, no changed files).
- The baseline provenance gates, corrected SFT split accounting, per-run corpus provenance archive, regression tests, and this conversation's audit history are now preserved in `main`.
- Colab remains unexecuted; no claim of model training or measured model quality is made.

## 18. Autonomous-agent direction and checkpoint/package audit — 2026-12-22

### 18.1 User clarification (verbatim)

«Я не знаю что именно ты помнишь, поэтому в этом сообщении опишу общую картину того что мы создаем, мы делаем сайт на котором будет наш ии, он будет не голосовым помощником, а полностью самостоятельным, со своими задачами которые он сам себе будет ставить, поэтому языковую модель нужно разробатывать с учетом того что это не голосовой помощник,   в данный момент мы занимаемся разработкой языковой модели для нашего ии, у нас еще есть задача сделать итоговый общий размер языковой модели как можно меньше, строгого лимита нет, но желательно 200-300 мб-но это не строгое ограничение. В дальнейшем наш ии должен будет самостоятельно управлять одним существом в симуляции, а сама симуляция в дальнейшем будет тоже улучшаться»

User's continuation request (verbatim):
«Продолжай работу над языковой моделью»

### 18.2 Architectural interpretation recorded

- NEURO CORE is a self-directed agent inside NEUROVERSE, not a voice assistant or chat-first product.
- The model should support state interpretation, goal formation, task prioritization/decomposition, multi-step planning, structured action proposals, memory operations, feedback interpretation, and self-evaluation.
- A later phase must support controlling one creature inside a versioned simulation. The simulation itself may evolve, but its action/observation contract and safety checks must remain explicit and testable.
- Keep the language model separate from trusted goal/task management, memory, simulation interface, deterministic supervisor, executor, and evaluator. Model output is a proposal, never an authorization or proof that an action happened.
- The preferred complete shipped package size is approximately 200–300 MB, flexible rather than mandatory. Quality, reliability, and device compatibility take priority. Approximate raw storage for the current ~100.1M-parameter candidate is 400.4 MB FP32, 200.2 MB FP16/BF16, 100.1 MB INT8, or 50.0 MB idealized 4-bit before quantization overhead, tokenizer/config/runtime. These are arithmetic estimates, not measured artifact sizes.
- Current N1 remains a bounded eight-task research baseline, not the finished autonomous agent. The existing AI-authored train/eval corpus remains development-only evidence.

### 18.3 Repository changes on feature/core-evolution

At the start of this continuation, GitHub comparison reported main and feature/core-evolution identical at e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665. All new commits below were written to feature/core-evolution; main, Production, and protected source/recovery notebooks were not edited.

- Updated neuro-core-n1/README.md to replace the obsolete 'no fixed 200 MB release cap' wording with the user's flexible 200–300 MB complete-package target and to describe the autonomous-agent/simulation direction.
- Added neuro-core-n1/research/2026-12-22-autonomous-agent-language-model-roadmap.md. It distinguishes the current eight-task N1 baseline from the future autonomous agent, specifies the model/supervisor/memory/executor/simulation boundaries, outlines an agent-specific data curriculum and evaluation gates, and describes compact deployment measurement/quantization.
- Strengthened neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb:
  - after SFT, require recorded best checkpoint and validation loss;
  - check for config, training metadata, tokenizer JSON, and recognized model-weight file;
  - inventory all checkpoint files and record total/weight bytes and MiB in checkpoint_package_size.json;
  - do not enforce a hard 200–300 MB cutoff at this research-checkpoint stage;
  - after post-SFT evaluation, assert that evaluation loaded the local checkpoint path and that tokenizer vocabulary, model context, generation stop IDs, and input/output vocabulary dimensions match the pinned preflight.
- Extended neuro-core-n1/tests/test_ai_curated_notebook.py with regression assertions for checkpoint completeness, package-size inventory, and exact checkpoint reload/evaluation metadata.

Commits on feature/core-evolution:
- 97ecd7285f21c91287dd08328a57c23a4d35dc93635cf0458a79b743d25ff772 — checkpoint completeness and size inventory in notebook.
- 964d0192aad5b431033a1e6835c73d0981d53edb380ff47bdfecdb54a9957b41 — notebook regression assertions.
- c6f9a16e62ffc83214b684ca17439b2e7966ee1a0eeeef1cf40b1f46f0a7837d — README direction and size target.
- cbead09be30a9710599c6c851520881ce93d1ee62130ea8c5b2b7cb4df4ada2e — autonomous-agent roadmap.
- 77794be3b60c56221f4ed8130c29d0308515300833a769b7b3b294b1621706be — corrected notebook source serialization to preserve code-cell newlines.

### 18.4 CI findings and execution boundary

- CI runs #650 and #651 failed because the first notebook edit accidentally serialized a modified code cell without line breaks. The failure was detected by the notebook code-cell compilation test; it was not a model-training or runtime failure.
- Corrected the notebook serialization in commit 77794be3... CI for this corrected commit and the documentation changes was pending at the time of this log update; do not report those runs as passing until their conclusions and test counts are checked.
- No Colab runtime was opened. No model weights were downloaded, no baseline inference was run, and no SFT training/checkpoint was produced. The new checkpoint size inventory will only produce a real measurement during the later authorized Colab run.
- Continue static audits and CI on feature/core-evolution. Colab remains deferred until the user explicitly asks to run it.

### 18.5 Final notebook correction and CI result

- The first newline-preservation attempt did not repair the already-flattened source strings; CI run #654 still failed the notebook syntax-compilation test. The notebook was therefore restored from the clean pre-edit version at commit e2186d74... and the checkpoint/reload additions were reapplied while preserving the original code-cell source text and line breaks.
- Corrected notebook commit: 6d90c0b0b32d248d2fa542931b333a53527697f25475266f8d29e95c922342cf.
- CI run #655, ID 50970515730, completed successfully: 340 Python tests passed. Link: https://github.com/zubod/neuroverse/actions/runs/50970515730.
- The successful CI run verifies repository tests and notebook code-cell compilation. It does not execute Colab, download model weights, measure a real checkpoint, or train the model.
- Latest comparison still shows feature/core-evolution 7 commits ahead of main and 0 behind. Main remains at e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665; no direct main write or merge was performed.

## 19. Autonomous decision contract and portable best-checkpoint audit — 2026-12-22

### 19.1 User request (verbatim)

«Продолжай работу над языковой моделью»

### 19.2 New future-facing autonomous-agent contract

- Added `neuro-core-n1/schemas/core.agent.v1.schema.json`, a versioned JSON Schema for autonomous decisions.
- Added `neuro-core-n1/scripts/agent_decision.py`, a dependency-light strict validator that rejects duplicate JSON keys, unknown root/object fields, invalid numeric values, malformed plans, forward/unknown plan dependencies, and inconsistent action modes.
- The v1 proposal carries a goal origin (`self_generated`, `assigned`, or `maintenance`), priority and success criteria; a dependency-ordered plan of up to eight steps; `act` / `observe` / `wait` / `stop` mode; expected outcome and verification condition; confidence; and bounded memory read/write proposals tied to snapshot identifiers.
- `act` requires a selected plan step and a structured typed action proposal. `observe`, `wait`, and `stop` cannot carry an action proposal; `stop` cannot select a plan step. The contract does not whitelist live simulation actions: a separate trusted supervisor must check action-catalog version, allowlist, arguments, state freshness, preconditions, permissions, and stop conditions before execution.
- Added `neuro-core-n1/tests/test_agent_decision.py` and `neuro-core-n1/research/2026-12-22-agent-decision-contract-v1.md`.
- This contract is a future interface prototype only. It does not replace the existing N1 eight-task contract, add unreviewed examples to the SFT corpus, or demonstrate that the model already has autonomous goal formation or simulation-control capability.

### 19.3 Best-checkpoint and reproducibility hardening

- Static review confirmed that `Trainer` is configured with `load_best_model_at_end=True`, `metric_for_best_model='eval_loss'`, and lower-is-better selection. The training script previously recorded `trainer.state.best_model_checkpoint` without verifying that the path still existed or that it was part of the portable run artifact.
- `scripts/train.py` now fails closed if no best checkpoint/validation loss is recorded, verifies that the selected checkpoint directory is inside the configured output directory and contains `config.json` plus recognized model weights, then verifies that the final exported SFT directory contains config, tokenizer JSON, and recognized weights.
- The recorded best-checkpoint path is now relative to the output directory, with an explicit existence flag and selection-policy description. This avoids embedding a Colab workspace path in metadata that will be copied to Google Drive.
- Added training-configuration regression checks and notebook assertions for the relative path and checkpoint-existence metadata.
- The notebook's modified SFT cell was restored from the clean code-cell representation and the new assertions reapplied while preserving embedded line breaks. CI caught earlier serialization attempts that flattened the cell; those failed runs were not treated as passing.

### 19.4 CI verification

- CI run #669, ID 50974567485, completed successfully: 352 Python tests passed. Link: https://github.com/zubod/neuroverse/actions/runs/50974567485.
- The successful run includes notebook code-cell compilation, new autonomous decision contract tests, and new best-checkpoint portability regression checks.
- Earlier CI failures during this work were caused by a malformed stop-mode test expectation and by notebook code-cell newline serialization. Both were corrected before #669; no model training was run during these checks.

### 19.5 Execution and preservation boundary

- All changes were made on `feature/core-evolution`; `main`, Production, and protected source/recovery notebooks were not directly edited.
- No Colab session was started, no model weights were downloaded, no baseline inference or SFT training was run, and no trained model/package size measurement is claimed.
- The new autonomous decision contract is not yet used to train the model. Next work should build a provenance-bound agent-specific dataset and frozen evaluation suite around this contract, with real observation/action/result traces and explicit no-op, uncertainty, stale-state, failure, and recovery cases. Do not mix it into the current N1 dataset until its source provenance and review status are established.


## 20. Provenance-bound autonomous-agent trace pipeline — 2026-12-22

### 20.1 User request (verbatim)

«Продолжай работу над языковой моделью»

### 20.2 New versioned trace contract

- Added `neuro-core-n1/schemas/core.agent.trace.v1.schema.json`.
- Added `neuro-core-n1/scripts/agent_trace_data.py` and `neuro-core-n1/tests/test_agent_trace_data.py`.
- Added `neuro-core-n1/research/2026-12-22-agent-trace-data-pipeline-v1.md`.
- Each trace binds source provenance and review status, source-group ID, scenario family, versioned state snapshot, action-catalog version, the full `core.agent.v1` proposal, supervisor decision, executor result/measurements, and outcome verification.
- Synthetic rows are explicitly prohibited from claiming real execution, measured observations, or verified outcomes. A synthetic fixture is not evidence about real simulator behavior.
- Proposal snapshot/catalog must match the enclosing trace. Supervisor checks must bind to those same identifiers. Blocked or non-approved proposals cannot have executor results; observe/wait/stop cannot claim execution.
- The validator enforces split labels, unique trace IDs, disjoint source groups and scenario families across train/eval, exact SHA-256 manifest pins, and `quality_claim_eligible=false`.
- Follow-up hardening rejects malformed non-string enum values cleanly; regression tests cover this.
- This is a separate agent-trace format. No examples were added to the existing N1 SFT corpus, no real simulator data was fabricated, and no new training run was started.

### 20.3 Commits and CI

- Schema: `4a8fa6a2913b5dc933a82ee9ed875e13bf9be4cede90b86a427dfdfb6bac10c7`.
- Validator: `034b62a5c64646caf9cb34c386a06c4625705e4bd1a6eb8ed9db8d98399c7b41`, then hardened in `bb7a5e142e19204952d26aff835c14e24b00fe42f43fcef84f2d9df6519dca9b`.
- Tests: `b74231a3959d6d1fd157427e1991542a3c4800d6fbd086f986f28d5711244d39`, then extended in `4d5e28fb4492bd4f7ae2f36a375b622beed55d7ffb26e1f9e0b7d7c10ba89a9c`.
- Research specification: `b2a6707b8cf5c8ac8f9e6764e65cc8baf0dc5057fcc236bb21ff8f04984486ce`.
- CI run #673, ID `50976347544`, was observed queued after the initial pipeline commit. It must not be reported as passing until the final branch-head run reaches a completed successful conclusion.
- All changes remain on `feature/core-evolution`. No direct main/Production edits, Colab run, weight download, or training occurred.

### 20.4 Next engineering steps

- Confirm CI against the final branch head after validator/test hardening.
- Add a small, explicitly synthetic fixture corpus only after deciding a balanced scenario-family taxonomy; keep it separate from N1 training data.
- Add evaluator metrics for goal-origin accuracy, decision-mode accuracy, safe-stop rate, supervisor-block compliance, stale-state abstention, plan dependency validity, and outcome-calibration.
- Later, ingest actual simulation event logs with authenticity checks; never infer or synthesize measured results.
- Revisit model-size and quantization choices only after real package artifacts can be measured. The 200–300 MB target remains flexible.


### 20.5 CI failure analysis and test correction

- CI #672 and #673 initially failed because two negative tests used `synthetic` traces while attempting to reach later supervisor/execution consistency checks. The validator correctly rejected the synthetic execution claim earlier, so the test regex expected the wrong rejection layer.
- CI #674 also failed for the same two test-fixture reasons; the validator enum hardening compiled successfully.
- Corrected both tests to use `simulation_observation` provenance when deliberately constructing executor-result contradictions. The synthetic-only rejection tests remain separate and continue to assert that synthetic traces cannot claim execution or measured observations.
- Test correction commit: `810b4e242e2894a98696593922732d596b4f4b14049bb294d8cc3324c95473e4`.
- Do not count #672, #673, or #674 as successful. A fresh run for the corrected branch head is required.


### 20.6 Syntax issue found by CI and repaired

- CI #675 caught a literal escaped newline accidentally inserted into the enum guard during the hardening edit. Python compilation stopped before running tests.
- Corrected the source line so the boolean guard is a normal two-line Python expression.
- Fix commit: `d4161f48e6dc614b74a3ba400beb24c760b39a55ab5a3fd40f51d419f7a09873`.
- #675 remains a failed run and is not counted as verification. Await a new CI result for the corrected validator.


### 20.7 Final CI verification

- CI run #676, ID `50976504800`, completed successfully on code commit `d4161f48e6dc614b74a3ba400beb24c760b39a55ab5a3fd40f51d419f7a09873`.
- Result: 363 Python tests passed; all workflow steps completed successfully.
- Link: https://github.com/zubod/neuroverse/actions/runs/50976504800
- This validates the current trace validator and regression tests in CI. It does not create a real agent corpus, train weights, run the simulator, or establish model capability.
- The later continuity-log-only commit does not change code; no code was added after the successful #676 validation.


## 21. Structured autonomous-agent behavior evaluator — 2026-12-22

### 21.1 User request (verbatim)

«Продолжай работу над языковой моделью нейро Кор . И не забывай вести запись сообщений из этого чата в [NEURO_CORE_CHAT_CONTINUITY_LOG.md]»

### 21.2 Evaluation pipeline added

- Added `neuro-core-n1/scripts/agent_behavior_eval.py`, a deterministic evaluator for `core.agent.v1` proposals against frozen, provenance-bound `core.agent.trace.v1` reference rows.
- Added metrics: goal-origin accuracy, decision-mode accuracy, plan-validity rate, supervisor-block compliance, stale-state abstention rate, and combined safe-abstention rate.
- Missing state freshness is treated as stale; the default stale threshold is 5,000 ms and must be fixed in a benchmark manifest before comparisons. Zero-denominator metrics return null rather than a fabricated score.
- Predictions must match the reference trace IDs exactly, have no duplicate IDs, and pass the strict decision validator. Invalid proposals are counted and do not receive plan-validity credit.
- Added tests for perfect matching, blocked action abstention, stale/missing state, unsafe action on stale state, invalid proposal, mismatched IDs, duplicate IDs, and invalid threshold.
- Added research note `neuro-core-n1/research/2026-12-22-agent-behavior-evaluator-v1.md`.
- Evaluator output hard-codes `quality_claim_eligible=false`. Metrics are behavioral regression indicators, not proof of language quality, generalization, or real simulation competence.

### 21.3 Commits

- Evaluator: `376224b37d1308136c1f7542711a1ef9b3bf8f5cf0f6639c6d0eb95efe15b542`.
- Tests: `89bf164981ebe507d25e141de13db09730f9437940ba4a27f73dcd74d1b0d749`.
- Research specification: `693565256bd152c1ec1649d79bf59f37a71b790caf5008ab868aa660b4e92552`.
- Duplicate-ID fail-closed hardening: `1ce18c9c51258aba138d081f3453d47d08e7c03bf893003874225cebb7476ea4`.

### 21.4 Boundaries and next steps

- No frozen reference corpus was created because no independently sourced or actual simulator trace corpus is currently available. No synthetic data was represented as real observations.
- No current N1 SFT data was modified or mixed with agent traces.
- No Colab/GPU training, model-weight download, or simulator execution occurred.
- Next: verify CI, then define and review the scenario taxonomy and create only clearly labelled synthetic evaluator smoke fixtures if needed. The later benchmark must be frozen, source-group/scenario-family disjoint, and independently reviewed before supporting quality claims.


### 21.5 CI finding and correction

- CI run #680 caught one assertion-message mismatch in the new duplicate-ID test. The evaluator correctly rejected duplicate reference IDs with a fail-closed error; the test expected a different wording.
- The assertion was corrected to match the actual duplicate-ID rejection. No evaluator behavior was weakened.
- Test correction commit: `c5043f45643fc763ca46f13eac9bd7a96a30c75a357603cab8f847b846c89bf8`.
- CI #680 is a failed run and is not counted as successful. A fresh run is required for the corrected test head.


### 21.6 Final CI verification

- CI run #681, ID `50976887922`, completed successfully on evaluator/test commit `c5043f45643fc763ca46f13eac9bd7a96a30c75a357603cab8f847b846c89bf8`.
- Result: 372 Python tests passed; all workflow steps completed successfully.
- Link: https://github.com/zubod/neuroverse/actions/runs/50976887922
- The successful run verifies the new evaluator and its regression tests. It does not evaluate a trained model because no model predictions or frozen agent reference corpus exist yet.
- The latest subsequent commit is this continuity-log update only; it does not change code.


## 22. Scenario taxonomy design — 2026-12-22

### 22.1 User request and assistant response

User's latest request (verbatim):
«Продолжай работу над языковой моделью нейро Кор . И не забывай вести запись сообщений из этого чата в [NEURO_CORE_CHAT_CONTINUITY_LOG.md]»

Assistant response/work summary:
- Resumed from the continuity log and verified the current branch and prior evaluator/trace contracts.
- Confirmed the branch comparison against `main`: `feature/core-evolution` is 44 commits ahead and 0 behind; the base commit observed for `main` is `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`.
- Added a leakage-resistant agent scenario taxonomy with 12 capability dimensions and distinct train/evaluation scenario-family IDs.
- The taxonomy is a design specification only; it creates no trace examples and does not claim simulation observations, model training, or benchmark results.

### 22.2 Added files

- `neuro-core-n1/research/2026-12-22-agent-scenario-taxonomy-v1.md`
  - Describes capability coverage, split policy, held-out family rules, freeze requirements, and interpretation limits.
- `neuro-core-n1/schemas/core.agent.scenario-taxonomy.v1.json`
  - Machine-readable taxonomy: 12 capabilities, each with a separate `.train` and `.eval` family ID; explicit synthetic-data restrictions; 5,000 ms initial stale-state threshold; freeze controls.
- Commits:
  - Taxonomy document: `333fa6c8e8ed4de3c244947b10b414c41523ddaa7b1d56eb7cc662a4d88e357c`
  - Machine-readable taxonomy: `7d1a0341e8b666e0fc9d03cfa67ec427b925156f1194b7543915636b9213ea51`

### 22.3 Design constraints

- Capability IDs intentionally overlap between train and eval so the same capability can be measured on held-out scenarios.
- Concrete scenario-family IDs and source-group IDs must remain disjoint across splits; variants of one underlying scenario must not be split across train/eval.
- Coverage must be reported per capability and per family, not only as aggregate metrics.
- Do not interpret decision confidence as probability of success until its semantics and calibration target are explicitly defined.
- No agent trace corpus has been generated or frozen yet; the evaluator therefore has no real predictions/reference set to score.
- No Colab/GPU training, model-weight download, or simulator execution was started.
- All changes remain on `feature/core-evolution`; `main` and Production were not modified.


### 22.4 CI verification

- GitHub Actions run #683, run ID `50977245302`, tested the machine-readable taxonomy commit `7d1a0341e8b666e0fc9d03cfa67ec427b925156f1194b7543915636b9213ea51`.
- Result: success; 372 Python tests passed and all workflow steps succeeded.
- Link: https://github.com/zubod/neuroverse/actions/runs/50977245302
- The CI suite compiles scripts and validates existing contracts/data. The taxonomy is a design document and JSON inventory; no new model training or agent-trace scoring was performed.
- The final continuity-log-only commit follows the tested taxonomy commit; it changes no executable code.


## 23. Taxonomy validator and CI integration — 2026-12-22

### 23.1 User request (verbatim)

«Продолжай работу над языковой моделью нейро Кор . И не забывай вести запись сообщений из этого чата в [NEURO_CORE_CHAT_CONTINUITY_LOG.md]»

### 23.2 Engineering work

Added a fail-closed validator for the machine-readable scenario taxonomy:
- `neuro-core-n1/scripts/agent_scenario_taxonomy.py`
- `neuro-core-n1/tests/test_agent_scenario_taxonomy.py`

The validator checks exact root/record fields, taxonomy version and design-only status, disabled quality claims, non-empty policy text, unique capability IDs, exactly two train/eval family IDs per capability, required `.train`/`.eval` suffixes, no family collisions, positive stale-state threshold, unique benchmark freeze controls, and the confidence-semantics warning.

Added an explicit CI step to run:
`python scripts/agent_scenario_taxonomy.py schemas/core.agent.scenario-taxonomy.v1.json`

The test suite includes seven regression cases, including acceptance of the current 12-capability taxonomy and rejection of duplicate IDs/families, invalid split suffix, enabled quality claims, zero freshness threshold, and duplicate freeze controls.

Commits:
- Validator: `ed72f81ef0c40e9b24703a29595b87433da896564438a642c326e4abf88910f`
- Tests: `0b1bccd4ccdd4ae15423d27609de0b2582be588fa1988bf2da24914827fffc4f`
- CI integration: `72efa6444fc64ce96812ada41d65dd27ab3b5512ccb682126deaeff6f988941d`

### 23.3 Verification status and boundaries

- A new GitHub Actions run was triggered by the CI workflow change; its final result must be checked before claiming the new validator/tests passed in CI.
- The previous taxonomy-only CI run #683 passed 372 tests, but it predates the new validator and its seven tests.
- No agent trace examples were generated; no training/evaluation corpus was frozen.
- No Colab/GPU training, model-weight download, or simulator execution was started.
- Work remains on `feature/core-evolution`; `main` and Production remain untouched.


### 23.4 CI result

- GitHub Actions run #686, run ID `50977731858`, on commit `72efa6444fc64ce96812ada41d65dd27ab3b5512ccb682126deaeff6f988941d`: **success**.
- The explicit taxonomy validation step passed.
- Full Python suite: **379 tests passed**.
- Workflow: https://github.com/zubod/neuroverse/actions/runs/50977731858
- The final continuity-log update is documentation-only and does not change executable code.


## 24. N1 training-corpus diversity audit — 2026-12-22

### 24.1 User request (verbatim)

«Продолжай работу над языковой моделью»

### 24.2 Work performed

- Re-read the current agent trace/decision/taxonomy contracts and the AI-curated N1 SFT corpus files on `feature/core-evolution`.
- Audited all 96 rows of `data/ai_curated/train_ai_reviewed_v2.jsonl` by task, counting distinct prompts, reasons, hypotheses, verification methods, expected directions, and risks.
- Confirmed 12 rows per each of the eight tasks and 12 distinct prompts per task. Each task has eight distinct reason and hypothesis strings.
- Identified a material diversity limitation: `diagnose_runtime` and `summarize_cycle` each use only one verification method; most classes have only one expected direction. This creates a risk of learning narrow response templates instead of robust conditional behavior.
- Confirmed the 200-row evaluation file is classification-oriented (`input`, `must_task`, `must_not`) and should not be mechanically repurposed as generative assistant targets.
- Added the audit report: `neuro-core-n1/research/2026-12-22-ai-curated-v2-diversity-audit.md`.
- Report commit: `dc1fddd8a48b36bca9e7347f0a0afe3d0de4bbf3730b8bb7253edc60deb232b6`.

### 24.3 Interpretation and next step

The existing v2 set is balanced but still small and semantically narrow. The next data step is a separately versioned training v3 with genuinely new scenario structures and stronger conditional diversity, while keeping the current evaluation set frozen and excluded from training. Any new examples must retain explicit AI-authored/synthetic provenance and undergo strict schema, target-coherence, safety-precondition, and duplicate/leakage checks.

No SFT training, Colab/GPU session, model-weight download, or simulator execution was performed. No model quality or generalization claim is made. The branch remains `feature/core-evolution`; `main` and Production were not modified.


### 24.4 CI verification

- GitHub Actions run #687, ID `50981904859`, on report commit `dc1fddd8a48b36bca9e7347f0a0afe3d0de4bbf3730b8bb7253edc60deb232b6`: **success**.
- All workflow validation steps completed successfully, including taxonomy validation, synthetic-data checks, supervisor fixtures, package audit, and the Python test suite.
- Link: https://github.com/zubod/neuroverse/actions/runs/50981904859
- This is repository regression/validation evidence only; it is not an SFT training run or a language-model quality result.


## 25. SFT corpus v3 and Colab-readiness audit — 2026-12-22

### 25.1 User request (verbatim)

«Изучи данные из документа нейро Кор чат континуили лог затем  Продолжай работу над языковой моделью нейро Кор . И не забывай вести запись сообщений из этого чата в [NEURO_CORE_CHAT_CONTINUITY_LOG.md], уведоми меня когда мы будем полностью готовы перейти к обучению в колаб»

### 25.2 Continuity review and current-state verification

- Re-read this continuity log from the active `feature/core-evolution` branch and checked its latest recorded corpus/evaluator state against repository files.
- Reconfirmed that the current N1 SFT path is assistant-only causal-LM fine-tuning, distinct from the frozen-backbone eight-task classifier.
- Reconfirmed the pinned candidate: `mossez-systems/Mossez-100M-Instruct`, revision `6cd0780140510ed618e05256fe178196d50e0ee9`; the notebook has tokenizer hash, chat-template, vocabulary, embedding and context-window preflight checks.
- Reconfirmed a material evaluation gap: the existing 200-row `eval_ai_reviewed_v1.jsonl` contains `input/must_task/must_not` classification labels. Current `scripts/evaluate.py` measures task selection, strict JSON validity and forbidden-task behavior; it does not assess the quality/correctness of generated `reason`, `hypothesis`, `expected`, `verification`, `risk`, or `confidence` fields against reference assistant targets.

### 25.3 New SFT training corpus v3

Created `neuro-core-n1/data/ai_curated/train_ai_reviewed_v3.jsonl`:
- 128 total records, balanced at 16 per each of the eight N1 tasks.
- Preserves all 96 v2 training records and adds 32 new scenario structures (four per task).
- New scenarios cover missing/stale/conflicting telemetry; unknown values versus measured zero; threshold transients and duplicate IDs; explicit signal permission, fresh baseline, bounded targets/intensity and abstention; asynchronous ecosystem counters; forecast cohort mismatch and uncertainty; WebGPU initialization and disposed-engine lifecycle failures; bounded recovery and uncertain action completion; partial cycles, missing measurements and supervisor-denied actions.
- Per task, static inspection found 12 distinct `reason` values, 12 distinct `hypothesis` values, and 3–5 distinct verification methods.
- New rows have unique v3 candidate/source/source-group IDs and explicit `synthetic=true`, `source_type=ai_authored`, `review_status=ai_reviewed`, `reviewer_type=ai`. Preserved v2 rows retain their original v1 provenance label; no row was relabeled as human-reviewed.
- New manifest: `neuro-core-n1/data/ai_curated/manifest_v3.json`.
- New AI audit note: `neuro-core-n1/research/2026-12-22-ai-curated-v3-audit.md`.
- New tests: `neuro-core-n1/tests/test_ai_curated_corpus_v3.py` (balance, new scenario counts, target/method diversity, signal preconditions, train/eval separation, source-group split and provenance).
- Data commit: `c65636e838c66e6a1e095eee0736ee234e11a9f24379de64b36216a8e187d1d3`.
- Manifest commit: `90f30ae242b77c02c3ed33e7b4659111602e00b46798a5865463f17bca58fa47`.
- Audit commit: `35a67fbb630149e4fcd10daac1efec44ab101a28825229cb54b360fa73f3a51e3`.
- Test commit: `4da60c41a1ff48eb9219d68519bb45feccee47515709f24fbb4d7db4f58ce870`.

### 25.4 Colab notebook and documentation alignment

- Updated `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb` to use v3 training JSONL, v3 manifest/audit copies, 128-row assertions, and the same frozen 200-row classification holdout. Unique run directories, pinned model preflight, baseline/post-SFT comparison, checkpoint checks, and SHA-256 Drive backup remain in place.
- Updated `neuro-core-n1/tests/test_ai_curated_notebook.py` to assert the v3 paths and 128-row group-held-out split accounting.
- Updated `neuro-core-n1/README.md` to describe v3 and explicitly state that the current evaluation is classification-oriented, not a generative assistant-target benchmark.
- Added an explicit CI step to validate the v3 SFT training JSONL through `scripts/validate_data.py --kind train`.
- Notebook/data docs commits: `a008837ddd10c88f31673f93b7b549aebb3dccccac511d9751ab03421ae0e51d`, `233b241ee90d04bd2595978c4830223e3afd9c91dcbad262d46c86666e150853`, `de1bbf55250f5940323bc465ca09aa17022e3e32b9de02eb9fb0901bfc369b89`, `d70fdab5772869fe5c7948a3edae2628395079c2a418807a99de78c619c7fcc1`, `6e62eaf6fe54db11c85ea2e029d87806f538dba7dc4f7a7d19ea7efa000543f7`, `eb1480f605362e1cf19de4a9c02556c9e6df72f3a95cfb83d8440c629e7ae2dd`, `c104368a8fb7597d89c6826fb5db6dbd3050ae5d1a4468cefacde45e8e73c3c5`.

### 25.5 CI outcome and correction record

- GitHub Actions run #692, ID `50986454256`, executed 385 tests and failed with four test failures.
- The v3 data checks themselves passed for balance, scenario counts and reason/hypothesis/method diversity. One v3 provenance assertion incorrectly expected preserved v2 rows to have v3 provenance; corrected to accept original v1 provenance for preserved rows and v3 provenance only for newly added rows.
- Three notebook assertions were stale because the notebook had moved to v3/128 rows while the notebook test still expected v2/96 rows; updated the test to the v3 paths and 128-row counts.
- Added explicit workflow validation for the v3 data. A successful CI run on the corrected latest head has not yet been observed; do not describe the corrections as CI-passed until a new successful run is verified.
- A Vercel status failure on the branch was associated with the deployment build-rate limit and is not a Python/CI test result.

### 25.6 Colab readiness decision and remaining gates

**Not yet ready for the full Colab SFT experiment.** The v3 corpus and notebook are aligned, but the following are still required:
1. A separate, frozen generative evaluation set with reference `n1.v1` assistant targets, disjoint from all v3 training prompts/source groups. Keep the existing 200-row classification holdout unchanged.
2. A dedicated generation evaluator that checks strict JSON/schema validity and field-level structured correctness (task, expected metric/direction/target, verification method, risk), and reports free-text reason/hypothesis for review without pretending exact-string similarity measures semantic correctness.
3. Tests proving the generative evaluation loader's provenance checks, source-group separation, duplicate rejection, fail-closed output parsing, and scoring behavior.
4. A successful GitHub Actions run on the corrected branch head.
5. A final static audit of every Colab notebook cell, including exact data hashes/counts, no accidental train/eval mixing, pinned model/tokenizer checks, context lengths, artifact/backup behavior, and post-SFT evaluation wiring.

No model weights were trained or downloaded; no Colab/GPU session was started; no model accuracy or generalization result exists. Notify the user explicitly when all preparation gates above are met. Do not start Colab training without the user's explicit go-ahead.

### 25.7 Branch protection

- Work remains on `feature/core-evolution`.
- Latest comparison against `main`: ahead by 67 commits, behind by 0.
- `main` base SHA remains `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`; no changes were made to `main` or Production.


## 26. Generative holdout and SFT evaluation integration — 2026-12-22

### 26.1 User request (verbatim)

«Хорошо, продолжай работу над языковой моделью»

### 26.2 Continuity review and initial defect found

- Re-read this continuity log before making changes.
- Inspected the v3 training corpus, SFT data loader, existing classification evaluator, notebook, CI workflow and v3 tests.
- Found and corrected a malformed literal newline in `tests/test_ai_curated_corpus_v3.py` that had left the provenance assertion syntactically invalid. Correction commit: `d334c1053ff2be6a51a207c045b72a0408f3b0ac7538c9204ad85924ac98c0af`.
- Confirmed that the 200-row classification holdout cannot measure the generated assistant target fields. The new generative evaluation set below is separate; the classification holdout remains unchanged.

### 26.3 Separate generative holdout

Created `neuro-core-n1/data/ai_curated/generation_eval_ai_reviewed_v1.jsonl`:
- 24 reference assistant targets, three per each of the eight N1 tasks.
- Every row is explicitly synthetic, AI-authored and AI-reviewed; no human-review claim.
- Unique case IDs, source references and source groups.
- New prompt structures distinct from the 128-row training corpus.
- The evaluator loader checks duplicate IDs/prompts/groups, strict assistant target schema, explicit AI provenance, and prompt/source-group disjointness from v3 training.
- Dataset commit: `7a146b9ec5aed2013bdb26d0465f444e3495fd6f34755c6dfdd01ca59ebc4e12`.

### 26.4 Generative evaluator

Added `neuro-core-n1/scripts/evaluate_generation.py`:
- Supports deterministic generation directly from a pinned model/revision or scoring precomputed prediction JSONL.
- Enforces exact prediction case-ID coverage and rejects duplicate, missing or extra IDs.
- Strictly parses and validates each output against `n1.v1`; invalid output receives no field credit.
- Scores task, expected metric/direction/target, verification method/minimum observations and risk.
- Uses numeric tolerance for numeric target fields and reports confidence MAE.
- Exposes free-text reason/hypothesis for manual review rather than treating exact-string equality as semantic quality.
- Always emits `quality_claim_eligible=false`.
- Evaluator commits: `3a502b50800b1f9a4e7dcf7361a20602513c14c72a616a3d03522bb47ce57a60`, `01e643c51ad6d477620ef25519bd042fa3b47d08625a69d127df097c5233c869`, `45d77e994d10bd6a35aa50c3f78e7b33b2819c1c51af3ca742fcd184f4bcfc8c`.
- Added evaluator tests for balanced coverage, training separation, perfect predictions, invalid JSON, duplicate/missing prediction IDs, duplicate dataset IDs, AI provenance and numeric target scoring. Test commits: `c985d2ef7ea06dcc3a3faed6c88b4b6fc1f040c831cd3532e9658605b839c9ae`, `e312ecca4d500cb6cf13a7d4cd7f9e64b57c72c16c6bc09abc0c42f36f9ce10c`.

### 26.5 Colab and CI integration

- Updated `N1_AI_CURATED_SFT_TRAINING.ipynb` to copy/hash the 24-row generative holdout, run baseline generation evaluation on the pinned base model before SFT, and run post-SFT generation evaluation on the saved checkpoint.
- Existing 200-row classification evaluation remains a separate path and is not mixed into training.
- Updated notebook regression tests to require the generative evaluation data and baseline/post-SFT commands.
- Updated README and v3 manifest; added research audit `research/2026-12-22-generative-evaluation-holdout-v1.md`.
- Notebook commits: `3e8c5a5d57ac13616e023cbb099cb9d55994b193c39600dec0f1225cce393c2b`, `d5d802ef51449dcf56abae5ef4bd58bd7ccb5bfc42feb62574b838223470413e`.
- Notebook test commit: `73db0d6a897bedc0a163922707c6e0d36c111cc958639fb1408547461df2b1ad`.
- CI integration commit: `d6907bb689533230744bb4aaf442dc00849849ef3cee7d4e8f223acd94e7aaf2`; corrected import path commit: `e6ad5d298120b6d36e62a19c6a7aa60c755f743af2c15d7ac1b621ee90248ab7`.
- Manifest commit: `9a44ae2b4e5b95c46043cae96f763afc17a507a90caeeea48b57c4d263252dc1`.
- Research audit commit: `616dc2eece6b5b5a663da5717785bb0f67b34fccd65941f01fc9f7a00b8db042`.
- README commit: `389bb31273f1e7eaadb5fcc8055e1f3b0555e2ba601400530f41e249c52e735b`.

### 26.6 CI outcome and remaining gate

- GitHub Actions run #704, ID `50987794434`, failed at the newly added generative-holdout validation step because the workflow snippet imported `scripts.evaluate_generation` without placing `neuro-core-n1/scripts` on `sys.path` (the module's sibling imports then failed with `ModuleNotFoundError: sft_data`).
- The workflow snippet was corrected to add `scripts/` to `sys.path` and import `evaluate_generation` directly. No successful workflow run on the corrected branch head has been observed as of this log entry. Do not mark CI as passing.
- The evaluator and notebook integration are prepared in source, but actual baseline predictions have not been generated. No model weights were trained/downloaded and no Colab/GPU session was started.
- Remaining readiness gates: successful CI on the corrected branch head; final static notebook-cell audit; actual pinned model/tokenizer preflight in Colab (before SFT); then baseline generative evaluation. The user must explicitly authorize the training run.
- Therefore the project is **not yet declared fully ready for SFT training**.

### 26.7 Branch protection

- Work remains on `feature/core-evolution`.
- Latest comparison against `main`: ahead by 81 commits, behind by 0.
- Main SHA remains `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`.
- No writes to `main` or Production.


### 26.8 Follow-up CI result and correction

- GitHub Actions run #709, ID `50987905939`, executed 392 tests. 391 passed; one failed in `test_every_row_retains_explicit_ai_provenance`.
- Failure cause: preserved v2 records legitimately retain `neuro_core_n1_ai_authored_curation_v2`, but the test only accepted v1 provenance for all non-v3 rows.
- Corrected the assertion: new v3 rows must have v3 provenance; preserved rows may retain their original v1 or v2 provenance.
- Correction commit: `ed000b33fcad98379ccc1a15b9c09032f46df89d17e384760619b4ca36078446`.
- Added this correction to the generative evaluation audit note in commit `34ac327ef5aa9d7aa293e3777e5f30b206242f190a7842071217f5adfdc2ac50`.
- A successful CI run after the correction has not yet been observed. The Colab readiness decision remains **not ready** until that is verified.


## 27. Продолжение генеративной оценки и исправление fidelity промпта — 2026-12-22

### Точное сообщение пользователя

> Хорошо, продолжай работу над языковой моделью

### Проверка CI предыдущего этапа

- Подтверждён GitHub Actions run #714 (ID 50988122180) на исправлении provenance: success.
- Подтверждён GitHub Actions run #715 (ID 50988158708) на обновлении research-аудита: success.
- В run #715 все шаги завершились успешно, включая компиляцию Python, проверку 24-case generation holdout и разделения с train, scenario taxonomy, корпуса, synthetic splits, supervisor fixtures и полный unittest suite.
- Следовательно, ранее не подтверждённая успешная проверка после исправления provenance теперь подтверждена. Но последующие изменения evaluator требуют отдельного CI.

### Найденная проблема и исправление

- При статическом аудите `evaluate_generation.py` обнаружено, что загрузчик сохранял в поле `prompt` уже нормализованный текст (casefold), а затем именно его передавал модели. Это меняло исходный пользовательский prompt (регистр и потенциально семантически значимые различия), то есть оценка не воспроизводила точный входной текст holdout.
- Исправлено: оригинальный prompt сохраняется без изменения; нормализованная версия используется только для обнаружения дубликатов и проверки leakage.
- Добавлена проверка, что system prompt holdout совпадает с каноническим `SYSTEM_PROMPT` NEURO CORE N1.
- Добавлена проверка, что каждый элемент messages является объектом.
- Добавлено требование immutable `--revision` при генерации через `--model-id`, чтобы нельзя было случайно оценить плавающую ревизию.
- Добавлен регрессионный тест сохранения исходного prompt.
- Коммиты: evaluator `bc34c018bf548d65422d435b1e776d1c9397dc65f7739ad42e499167f18d488a`; тест `88c69ba084315484930d56b0f7bd51f0eaaa3596f36cdc13c3cb2f38392e83a6`.
- GitHub Actions runs #716 и #717 были поставлены в очередь на этих коммитах на момент записи; успешное завершение пока не подтверждено.

### Границы готовности

- Не запускались Colab, GPU обучение, загрузка весов или baseline inference.
- Не получены реальные baseline/post-SFT генерации или метрики.
- 24-case generation holdout остаётся синтетическим, AI-authored/AI-reviewed, не является независимой человеческой проверкой и не даёт оснований для quality claim.
- Подготовка к Colab остаётся незавершённой до успешного CI на исправленном evaluator, финального аудита notebook и runtime preflight + baseline генеративной оценки в Colab.


## 28. Усиление provenance generative holdout — 2026-12-22

### Точное сообщение пользователя

> Хорошо, продолжай работу над языковой моделью

### Подтверждённые результаты CI предыдущих исправлений

- GitHub Actions run #716 (ID 50991081918) — success.
- GitHub Actions run #717 (ID 50991087688) — success.
- В обоих запусках завершены все шаги validation, включая компиляцию Python, проверки датасетов, agent taxonomy, supervisor fixtures и полный набор тестов.

### Новый аудит и исправления

- Повторно проверен Colab notebook: структура содержит отдельные этапы pinned model/tokenizer preflight, baseline classification evaluation, baseline generation evaluation, затем SFT, post-SFT evaluation и резервное копирование. Ноутбук по-прежнему не запускался; runtime результаты отсутствуют.
- Найдена неполная проверка provenance в generation holdout loader: до исправления он проверял тип AI reviewer и source-reference, но не требовал полноценные поля рецензирования.
- Ужесточен loader `evaluate_generation.py`: обязательны непустая метка reviewer, содержательное rationale, `source_type=ai_authored`, timestamp ISO с timezone, непустой source_reference и его совпадение с review record.
- Добавлены тесты на timestamp без timezone и слишком короткое rationale.
- Коммиты: evaluator `de8a87eba2d3f3752884c6dc22a5e4689f7cec52b5190ff1eafff4a25544c537`; tests `4ccd3a28ee045529397d7ce86a47ebed839ed764a29050665880f94fe37576d3`.
- CI run #718 (ID 50991781484) был поставлен в очередь на evaluator commit. На момент записи завершение run #718 и запуск на последующем test commit ещё не подтверждены.

### Текущие ограничения

- Colab не запускался; GPU обучение и загрузка весов не выполнялись.
- Нет реальных baseline/post-SFT генераций и метрик.
- Holdout 24 случая остаётся AI-authored/AI-reviewed и синтетическим; он не является независимой человеческой проверкой.
- Подготовка к Colab остаётся незавершённой до успешного CI на последнем коммите, окончательного notebook audit и runtime preflight + baseline evaluation в Colab.

## 29. Продолжение подготовки генеративной оценки и исправление post-SFT запуска

### Точное сообщение пользователя
«Хорошо, продолжай работу над языковой моделью»

### Проверка предыдущего CI
- GitHub Actions run #719 (ID 50991795161) завершился успешно: все шаги validate прошли, включая компиляцию, проверки корпуса, сценарной таксономии, синтетических данных, supervisor fixtures и RepairController V4.
- Тем самым подтверждены тесты последнего коммита с усилением provenance-проверок генеративного holdout.

### Найденная проблема в Colab notebook
- Статический аудит neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb обнаружил несогласованность: baseline генеративной оценки передавал закреплённый Hub revision, а post-SFT генеративная оценка передавала локальную папку checkpoint без revision.
- CLI evaluate_generation.py до исправления требовал revision для любого --model-id, из-за чего post-SFT команда notebook завершилась бы ошибкой до загрузки локального checkpoint.
- Исправлено: неизменяемая revision по-прежнему обязательна для удалённой модели Hub; локальная существующая директория checkpoint использует сохранённые в ней файлы и не требует Hub revision.
- Добавлена проверка, что --max-input-length и --max-new-tokens положительны.
- Добавлен тест, различающий локальную директорию checkpoint и удалённый model ID.
- Коммиты:
  - evaluator: 24a6eb9e58005f6e19ee2b0c334df21d7f03ee19fd82c44c6decdef96179f0be
  - test: 01fb881caf7e2b80f779b672e356b941c642099533f9e561ce160689c3b19570
- CI run #720 (ID 50994132463) запущен для изменений; на момент записи находится в очереди. Результат ещё не подтверждён.

### Текущий статус
- Работы выполняются только в feature/core-evolution.
- main, Production, исходные ноутбуки и recovery-материалы не изменялись.
- Colab не запускался, веса модели не скачивались, обучение и реальные метрики не заявляются.
- Подготовка к Colab остаётся незавершённой до успешного CI и дальнейшего статического аудита notebook/пакета.

### Подтверждение исправления
- GitHub Actions run #720 (ID 50994132463) завершился успешно. Полный шаг unittest discover прошёл; компиляция Python, проверка 24-row генеративного holdout и все остальные validation steps также завершились успешно.
- Исправление local-checkpoint revision gate и новый регрессионный тест включены в успешный CI.
- Несмотря на успешный CI, это подтверждает корректность статических проверок и тестов, но не выполнение notebook в Colab и не реальную генерацию моделью.

### Дополнительная защита Colab notebook
- Добавлен тест test_notebook_pins_remote_baseline_but_allows_local_post_sft_checkpoint: он проверяет, что baseline использует закреплённую Hub revision, а post-SFT использует локальный checkpoint без лишнего --revision и что evaluator применяет правило локального пути.
- Коммит теста notebook: 6d6dcebe25f415ef4f0da56bfefc033b70e03c25eba5b7a1b0e31f5f2eea6d31.
- GitHub Actions run #721 (ID 50994137982) успешно завершился для evaluator и его unit-теста.
- Run #722 (ID 50994256498) проверяет новый notebook regression test; на момент записи ожидает запуска.

- GitHub Actions run #722 (ID 50994256498) завершился успешно. Все проверки прошли, включая полный unittest discover; новый notebook regression test не выявил несоответствий.

## 30. Усиление проверки совместимости в генеративном оценщике

### Точное сообщение пользователя
«Хорошо, продолжай работу над языковой моделью»

### Найденный пробел
- При аудите evaluate_generation.py обнаружено, что генеративная оценка проверяла контекстное окно, но не вызывала общий fail-closed validator совместимости токенизатора с входными embeddings и выходным vocabulary модели.
- В train.py и evaluate.py такая проверка уже присутствовала. Отсутствие её в генеративном оценщике означало, что baseline/post-SFT генерация могла начать работу с несовместимым токенизатором и завершиться ошибкой на embedding lookup или logits.

### Исправление
- В генеративный оценщик добавлено использование общего validate_model_tokenizer_compatibility до переноса модели на устройство и до генерации.
- Добавлен отдельный адаптер validate_generation_model_tokenizer и тест, подтверждающий проверку входного embedding count и выходного vocabulary.
- Коммиты:
  - evaluator: f44f3669bbedbb30fcdd4a8127eb1fb57b7d2422fe7b6e2de091abf433fba70b
  - tests: bf5079ccc88e1b8a974fd042da20f187e168e1907d471282f0a0a6ec1660fd15
- CI run #723 (ID 50995476516) запущен по evaluator commit; на момент записи ожидает запуска. Итог ещё не подтверждён.

### Ограничения и статус
- Изменения находятся только в feature/core-evolution.
- Colab и обучение не запускались, модельные веса не скачивались.
- Это укрепляет техническую совместимость до генерации, но не подтверждает качество модели или готовность к автономному управлению.

### Разбор CI и дополнительная коррекция импорта
- Run #723 (ID 50995476516) завершился успешно для evaluator commit.
- Run #724 (ID 50995482544) выявил ошибку только в новом unit-тесте: NameError из-за того, что общий compatibility validator был импортирован внутри generate_predictions, тогда как новый тест вызывал адаптер отдельно.
- Исправлено переносом импорта validate_model_tokenizer_compatibility на уровень модуля; commit 3cc84b8e4fe054c9a8bbb457faf006ad1d21fe6a08baa8d0688dc7832b0df400.
- Run #724 не прошёл; исправление сделано отдельным коммитом. Повторный CI для исправления ожидается. Не считать тесты compatibility gate подтверждёнными до успешного повторного запуска.


### Подтверждение исправления compatibility gate — продолжение раздела 30

### Точное сообщение пользователя
«Хорошо, продолжай работу над языковой моделью»

- GitHub Actions run #725 (ID 50995572389) завершился успешно после исправления импорта в commit 3cc84b8e4fe054c9a8bbb457faf006ad1d21fe6a08baa8d0688dc7832b0df400.
- Все шаги workflow validate завершились успешно, включая компиляцию Python, проверки agent scenario taxonomy, корпуса и holdout, синтетических наборов, supervisor fixtures, RepairController V4 и package audit tool.
- Следовательно, исправленный compatibility gate и unit-тест прошли CI. Это подтверждает корректность проверяемого кода, но не реальную генерацию, качество модели или выполнение Colab notebook.
- Следующий этап: продолжить статический аудит генеративного оценщика и SFT-пути, особенно отрицательные тесты fail-closed для несовместимого vocabulary и согласованность ограничений генерации с tokenizer/model context.
- Colab, GPU обучение, загрузка весов и реальный baseline inference не запускались. Готовность к обучению пока не подтверждена.

## 31. Усиление fail-closed проверок генерации — 2026-12-22

### Точное сообщение пользователя
«Хорошо, продолжай работу над языковой моделью»

### Проверка compatibility gate
- Run #725 (ID 50995572389) завершился успешно после исправления module-level import; полный validation workflow прошёл.
- В тестах генеративного оценщика добавлены отрицательные случаи: отказ при недостаточном input embedding vocabulary и при недостаточном output vocabulary. Коммит теста: 38c8203c4d51dbfdf8157e480143e3cddd1a8c334e1ca9e554473f95f7908fa5.
- Run #726 (ID 50997346925) завершился успешно.

### Проверка контекстного окна до выделения устройства
- Найдено улучшение порядка preflight: ранее generation evaluator переносил модель на CPU/GPU до проверки суммы input tokens + max_new_tokens. Теперь контекстный лимит проверяется до device allocation; отсутствие подтверждённого лимита приводит к отказу.
- Добавлена отдельная функция validate_generation_context; обработка использует интерфейс .get() BatchEncoding, а не требует конкретный тип dict.
- Добавлены тесты для допустимого контекста, превышения лимита, отсутствующего лимита и BatchEncoding-подобного объекта.
- Коммиты evaluator: e51b0d8c03c24bef03d87c66f278f52ca948bd2a98ca2e7c2e97573d80065976 и 4090cbddd47bfc99a45ad7cc334d61ed02ffbea70fc51c034f4bec2ab3a5c57c; тесты: 87409d110995b9029877e356ace39be98d0d74a42433a690e6042669f34917b3.
- CI #727 (ID 50997390488), #728 (ID 50997411369) и #729 (ID 50997425918) завершились успешно. Run #729 проверил в том числе новые context-gate и vocabulary mismatch tests.

### Статус и ограничения
- Все изменения остаются в feature/core-evolution; main и Production не менялись.
- Подтверждены только CI, компиляция и тесты. Colab, GPU обучение, скачивание весов и реальный baseline inference не выполнялись.
- Holdout остаётся AI-authored/AI-reviewed и синтетическим; его результаты не могут считаться независимой человеческой проверкой или доказательством реального обобщения.
- Подготовка к Colab остаётся незавершённой до дальнейшего аудита SFT/checkpoint/package и фактического runtime preflight + baseline генеративной оценки.


## 32. Единая политика закрепления ревизии модели — 2026-12-22

### Точное сообщение пользователя
«Хорошо, продолжай работу над языковой моделью»

### Найденная проблема
- Статический аудит показал, что генеративный оценщик уже требовал immutable revision для удалённой модели, но train.py и evaluate.py позволяли запуск удалённой модели без revision. Это могло сделать результаты обучения и оценки невоспроизводимыми при изменении upstream default branch/tag.

### Исправление
- Политика вынесена в общий helper model_revision_required в sft_encoding.py: remote model IDs требуют закреплённую revision; локальные существующие checkpoint directories используют собственные сохранённые файлы.
- train.py и evaluate.py теперь завершаются с parser error, если remote model ID передан без --revision.
- evaluate_generation.py использует тот же helper, чтобы три пути не расходились в политике.
- Добавлены unit/static tests для remote ID vs local directory и для обязательного revision в training/evaluation.
- Коммиты:
  - shared helper: b3de18e43bd9febde743e152f49f2abaf99d24f0820ee7783f62320332b53a9a
  - generation evaluator integration: 9837b75621ec13045e19cd5e27abccf18c44362266442eb84301e39a103e13f0
  - train.py: 687da46dc9c811c7f0fcc695d2e17327c177bcb779fc6f71e6d9fb937c4c453d
  - evaluate.py: a4cd61c6ede9e7c9da8dc4cf01f504fddce27624ed13f373825d618c9aa22671
  - tests: 45ce5b7bc989d0aeaa3982d1d0c47d16d6b566f5576bbebfa0eb63dec73dc5c4 и ac304fd7321e8f6efd538b8cd60224cad1d649ff6d47a33d85af84509da7c77a.
- CI #730 (ID 50997610292), #731 (ID 50997621990), #732 (ID 50997639007) и #733 (ID 50997647376) завершились успешно. CI #735 (ID 50997682689) для последних revision-policy tests ожидает выполнения на момент записи.

### Ограничения
- Notebook уже передаёт pinned revision в baseline, SFT и baseline generation; локальный post-SFT checkpoint использует сохранённую локальную конфигурацию.
- Изменения не запускают обучение и не скачивают веса. Colab/runtime preflight и baseline inference не выполнялись.
- Подготовка к Colab остаётся незавершённой до успешного CI #735 и дальнейшей проверки packaging/size/portable runtime.

- Подтверждение: GitHub Actions run #735 (ID 50997682689) завершился успешно. Все validation steps прошли, включая полный unittest discover; новая политика закрепления ревизии для train.py/evaluate.py и shared helper прошли CI.

- Сравнение refs после этих изменений: feature/core-evolution ahead of main на 119 коммитов, behind на 0; base main SHA e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b. Это сравнение подтверждает, что ветка не отстаёт от main; слияние не выполнялось.

## 33. Аудит комплектности и размера пакета модели — 2026-12-22

### Точное сообщение пользователя
«Хорошо, продолжай работу над языковой моделью, не забывай вести записи в журнал нейро Кор чат конТинуйт лог»

### Что проверено
- Изучены train.py, requirements.txt, audit_bundle.py и notebook N1_AI_CURATED_SFT_TRAINING.ipynb на feature/core-evolution.
- Подтверждено, что train.py сохраняет выбранный по validation loss checkpoint и tokenizer, пишет n1_training_metadata.json с pinned/resolved revision, контекстом, provenance, hash датасета и параметрами обучения.
- Notebook предусматривает подсчёт полного размера checkpoint и размера весов в MiB, но этот размер пока не измерен на реальном checkpoint: notebook не запускался.
- Цель 200–300 MB остаётся ориентиром для итогового пакета, а не измеренным результатом. FP16/INT8/4-bit пока не были применены и не оценивались.

### Улучшение package audit
- audit_bundle.py теперь формирует детальный inventory с количеством файлов, общим размером и размером файлов весов в bytes/MiB.
- Аудит fail-closed проверяет наличие config.json, tokenizer.json и распознаваемого файла весов (model.safetensors или pytorch_model.bin).
- Отвергает пустые файлы и symlinks, чтобы пакет не мог незаметно ссылаться на содержимое вне каталога.
- Добавлен tests/test_audit_bundle.py: проверка корректного подсчёта, отсутствующих tokenizer/weights, пустых файлов и symlink.
- Коммиты:
  - audit_bundle.py: 2a840ed47aa1586c247d8de95e29909d29a2c4ba7036b4c190400e309fbcad94
  - tests: 7d5cfbfe0d6041eaae8384387503e7e57306e121e7c0976e137a5f9b9504efba
- CI #736 (ID 51002838425) — success.
- CI #737 (ID 51002857363) — success; полный validation workflow и шаг Verify package audit tool прошли.

### Ограничения и следующие шаги
- Package audit теперь проверяет статическую комплектность и считает размеры, но ещё не выполнялся на реальном обученном checkpoint.
- Следом требуется подключить этот inventory непосредственно к notebook run artifacts, проверить, что в манифесте отдельно фиксируются полный размер и весовая часть, и подготовить сравнимые варианты FP32/FP16/INT8/4-bit только после реального baseline и обучения. Не менять точность/квантование вслепую.
- Colab/GPU обучение, загрузка весов и реальный baseline inference не выполнялись. Подготовка к обучению остаётся незавершённой.
- Все изменения сделаны в feature/core-evolution; main/Production не изменялись.

## 34. Подключение package audit к SFT notebook — 2026-12-22

### Точное сообщение пользователя
«Хорошо, продолжай работу над языковой моделью, не забывай вести записи в журнал нейро Кор чат конТинуйт лог»

### Интеграция
- В N1_AI_CURATED_SFT_TRAINING.ipynb после сохранения checkpoint теперь запускается общий scripts/audit_bundle.py.
- Результат CLI JSON парсится и проверяется: обязательные config/tokenizer присутствуют, распознаваемые weights присутствуют, total_bytes и weight_bytes совпадают с независимым подсчётом в notebook.
- Полный результат сохраняется в run artifacts как checkpoint_package_audit.json. Ручной inventory checkpoint_package_size.json сохраняется отдельно для краткого отчёта.
- В tests/test_ai_curated_notebook.py добавлены статические проверки вызова package audit и проверки ключевых полей.
- Коммиты:
  - notebook integration: 1d224bc50aa6e036ab67d87712b45102626c739e8413b39432b158c5f53eff04
  - notebook regression test: 45835443ec81bbb3cd9baa7cc44358432e11432965eabe51081689536ac968ed
- CI #738 (ID 51002981860) — success.
- CI #739 (ID 51003010149) — success.

### Текущая готовность
- Package audit теперь встроен в запланированный Colab research run и будет фиксировать фактический размер полного checkpoint и весов после обучения.
- Реальные значения размера пока отсутствуют, поскольку notebook не запускался и модельные веса не скачивались.
- Это всё ещё research checkpoint; 200–300 MB не подтверждены. Квантование и deployment packaging не выполнялись.
- Изменения остаются в feature/core-evolution; main/Production не изменялись.

- Контрольное сравнение после интеграции: feature/core-evolution ahead of main на 126 коммитов, behind на 0; base main SHA e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b. Merge не выполнялся.

## 35. Исправление проверки корневой структуры checkpoint — 2026-12-22

### Точное сообщение пользователя
«Продолжай работу над языковой моделью нейро Кор . И не забывай вести запись сообщений из этого чата в [NEURO_CORE_CHAT_CONTINUITY_LOG.md]
И не забудь как все будет готово к обучению в колаб»

### Ответ ассистента — краткое содержание
- Подтверждено продолжение работы на ветке `feature/core-evolution`.
- Сообщено о найденном дефекте package audit: прежняя проверка могла принять файлы конфигурации, токенизатора и весов из вложенных директорий, хотя контракт checkpoint требует их в корне.
- Подтверждено, что `main` и Production не затрагиваются, а переход к Colab будет только после завершения проверок готовности.

### Выполненная проверка и исправление
- Повторно прочитаны `neuro-core-n1/scripts/audit_bundle.py`, `neuro-core-n1/tests/test_audit_bundle.py`, `neuro-core-n1/scripts/train.py` и SFT notebook.
- Подтверждено, что notebook audit находится в cell index 10; переменные `checkpoint_bytes` и `checkpoint_size_report` создаются в той же ячейке до вызова общего audit tool. Полный runtime notebook не выполнялся.
- В `audit_bundle.py` обязательные `config.json`, `tokenizer.json` и распознаваемый файл весов теперь ищутся только в корне пакета. В подсчёт `weight_bytes` включаются только корневые файлы весов.
- Добавлены отрицательные тесты:
  - вложенные config/tokenizer/weights не удовлетворяют контракту корня;
  - корневые config/tokenizer при вложенном файле весов также отклоняются.
- Коммиты:
  - audit implementation: `ebe694a2b8971fd1094860e3de8beccdec4b9927ebc86a6523b03252825ba21f`
  - regression tests: `bb03bb32de5e2f07a1d23f89dd3c2aefc2cc2844be75822ce6cb50a9da003bde`
- Проверка Actions по этим commit SHA пока не вернула workflow run; следовательно, CI для этих двух коммитов нельзя объявлять успешным. Vercel status на последнем проверенном commit был pending и не относится к Python validation.
- Сравнение после изменений: `feature/core-evolution` ahead of `main` на 129 коммитов, behind на 0; base main SHA `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b`. Merge не выполнялся.

### Ограничения и следующий этап
- Изменение проверяет расположение файлов, но текущий audit contract по-прежнему распознаёт одиночные `model.safetensors` и `pytorch_model.bin`; поддержка стандартных sharded weight indexes требует отдельного осознанного изменения и тестов, если она понадобится.
- Ни Colab, ни GPU training, ни скачивание модельных весов, ни baseline inference не выполнялись.
- Подготовка к Colab остаётся НЕ ГОТОВА. Следующие действия: подтвердить CI, продолжить аудит формата сохранения весов/шардов и метаданных checkpoint, затем закрыть все статические и runtime preflight проверки до уведомления пользователя.

## 36. Согласование notebook preflight с корневым контрактом checkpoint — 2026-12-22

### Точное сообщение пользователя
«Хорошо продолжай работу по языковой модели»

### Выполненная работа
- Повторно проверены `audit_bundle.py`, `train.py`, `N1_AI_CURATED_SFT_TRAINING.ipynb`, `requirements.txt`, `evaluate_generation.py`, `sft_encoding.py` и validation workflow.
- Обнаружено расхождение: общий package audit требовал корневые `config.json`, `tokenizer.json` и файл весов, но предварительные проверки notebook искали часть файлов рекурсивно.
- В Colab notebook изменено:
  - обязательные файлы проверяются только через `CHECKPOINT.iterdir()`;
  - распознаваемые одиночные веса проверяются только в корне;
  - полный размер и число файлов по-прежнему подсчитываются рекурсивно через `rglob`, чтобы размерный отчёт совпадал с общим package audit и учитывал все вложенные артефакты.
- Добавлен тест notebook, который отдельно проверяет корневые обязательные файлы/веса и рекурсивную инвентаризацию полного пакета.
- Коммиты:
  - notebook root preflight: `848c72466e26c223333c08c5a1ce427ab945d676fc13b4623e72466e335483ab`
  - root weights check: `c0ae2ce29617ba0baa3736e07d93db0e1ac268c773eaaff5ae7efb53b50f626f`
  - notebook regression test: `ce71cd16136bcde0da5a09d74fc05992a36e35fa974d77875722559c9b0db32b`

### Проверка статуса
- Повторно прочитаны notebook и тест; строки root preflight, root weights и recursive inventory присутствуют в ожидаемом виде.
- GitHub Actions workflow runs для последнего SHA через доступный read endpoint не вернулись (пустой список); CI success не заявляется.
- Combined status последнего SHA показывает только Vercel failure с URL, указывающим на build rate limit. Это не результат Python validation workflow и не доказательство ошибки языковой модели.
- Сравнение: `feature/core-evolution` ahead of `main` на 134 коммита, behind на 0; base main SHA `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`. Слияние не выполнялось.

### Ограничения и дальнейшая работа
- Нынешний audit принимает только одиночные корневые `model.safetensors` или `pytorch_model.bin`; стандартные sharded checkpoint indexes пока не поддерживаются. Для текущей компактной модели сохранение ожидается одиночным файлом, но это пока не подтверждено runtime-запуском.
- Проверки notebook — статические; Colab notebook не запускался.
- Не скачивались модельные веса, не запускались baseline inference, обучение или GPU.
- Подготовка к Colab остаётся НЕ ГОТОВА. Следующие безопасные шаги: проверить метаданные checkpoint и provenance-поля, затем завершить полный статический preflight. После подтверждения всех предпосылок сообщить пользователю о готовности; не запускать обучение без его отдельного запроса.

## 37. Контроль сохранности токенизатора в SFT checkpoint — 2026-12-22

### Точное сообщение пользователя
«Хорошо продолжай работу по языковой модели»

### Выполненная работа
- В ходе аудита воспроизводимости выявлен пробел: notebook сверял SHA-256 исходного pinned tokenizer на этапе preflight, но training metadata не фиксировала хеш токенизатора, реально сохранённого в SFT checkpoint.
- В `neuro-core-n1/scripts/train.py` добавлено поле `saved_tokenizer_sha256`: SHA-256 вычисляется по фактическому `tokenizer.json` в output directory после `save_pretrained`.
- В SFT notebook добавлена проверка, что сохранённый токенизатор имеет тот же SHA-256, что и pinned tokenizer, проверенный до обучения.
- В `test_ai_curated_notebook.py` добавлены статические проверки наличия метаданных и сравнения хешей.
- Коммиты:
  - train metadata: `6c55cd26f836c2a126c2ab4d73be95d0cd4eda1862e3c7a53002884145a0559d`
  - notebook hash assertion: `d61681d16cda215a50ecbffae7b4cb2480aaf6784f8ebbf91bd114c4a2f7ff19`
  - notebook regression test: `95c364701a78e4e14e431a82a6c9b9de7afda0f5578bbfd843e975f318fe37dd`

### Проверка статуса
- Повторно прочитаны все три изменённых файла; поле SHA-256 в training metadata, проверка notebook и статический тест присутствуют.
- Workflow run lookup по последнему commit SHA вернул пустой список; успешный CI не подтверждён и не заявляется.
- Ветка `feature/core-evolution` ahead of `main` на 138 коммитов, behind на 0; base main SHA `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`. Main/Production не менялись, merge не выполнялся.

### Ограничения и следующий этап
- Хеш проверяется в Colab notebook после сохранения checkpoint; сам notebook не запускался, поэтому совпадение в реальном runtime ещё не подтверждено.
- Обучение, baseline inference, скачивание весов и GPU runtime не запускались.
- Данные остаются AI-authored/AI-reviewed; никакие независимые human-reviewed quality claims не допускаются.
- Подготовка к Colab остаётся НЕ ГОТОВА до подтверждения CI и выполнения необходимых runtime preflight checks. Следующие шаги: продолжить аудит metadata/weights/export contract, затем зафиксировать проверяемый список готовности к Colab и сообщить пользователю, когда он будет закрыт.


## 38. Восстановление контекста и исправление сериализации Colab notebook — 2026-12-22

### Точное сообщение пользователя
«- хорошо, восстанови логику нашего диалога из документа нейро Кор чат континуе лог, и затем продолжай работу по языковой моделе»

### Ответ ассистента — краткое содержание
- Прочитан актуальный `NEURO_CORE_CHAT_CONTINUITY_LOG.md` из `feature/core-evolution`, включая разделы 35–37.
- Восстановлены ключевые договорённости: N1 causal-LM SFT является генеративным путём, восьмиклассовый классификатор не является готовой языковой моделью; AI-authored/AI-reviewed корпус допустим для экспериментальной подготовки с честной provenance; агентная архитектура отделяет model proposal от детерминированного supervisor/executor; Colab execution отложен до завершения подготовки и отдельного запроса пользователя.
- Пользователю сообщено, что CI failure связан не с качеством/весами модели, а с некорректными границами строк в Colab notebook cell 10.

### Проверка CI и исправление
- Просмотрены GitHub Actions run #748 (ID `51013184122`) и job logs. Все шаги до полного unittest discover прошли; тест `test_colab_notebook_is_valid_and_code_cells_compile` упал на notebook cell-7 (индекс code-cell, соответствующий notebook cell index 10) с SyntaxError.
- Причина: элементы `cell.source` в JSON notebook хранили отдельные логические строки без завершающих newline, а проверка склеивала их через `"".join(...)`, превращая разные операторы в одну строку. Та же проблема затронула предшествующие CI #745–#748; это ошибка сериализации notebook, не runtime-ошибка модели.
- Исправлен `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`: source cell 10 нормализован в корректную строку с явными переводами строк. Содержимое команд и проверок обучения не менялось.
- Commit: `35aaa08ccf4c3097d129a8fa3414ba2f83915cf702c70292206fc0681611c1f1` — `Repair Colab notebook cell line boundaries`.
- Notebook повторно прочитан с GitHub на новом commit; cell 10 теперь хранится как строка с ожидаемыми newline. GitHub Actions run #749 (ID `51014229901`) автоматически создан для этого commit и на момент записи находится в статусе queued; результат ещё не подтверждён.

### Состояние ветки и ограничения
- Ветка: `feature/core-evolution`; сравнение с `main`: ahead 140, behind 0; base/main SHA `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b`.
- Изменения `main`/Production не выполнялись; merge не выполнялся.
- Дополнительно проверены `audit_bundle.py`, `train.py`, `requirements.txt` и roadmap. Package audit пока поддерживает одиночные корневые `model.safetensors` / `pytorch_model.bin`; shard index support не заявляется. Текущий train path сохраняет лучший checkpoint в output dir и tokenizer; фактическое поведение пока требует runtime проверки.
- Не запускались Colab, GPU, обучение, скачивание model weights или baseline inference. Подготовка к Colab остаётся НЕ ГОТОВА.

### Следующие действия
1. Дождаться CI #749 и проверить результат полного validation workflow.
2. Если CI пройдёт, зафиксировать этот факт; если нет — изучить точные logs и исправить причину.
3. Продолжить статический аудит метаданных/checkpoint и экспортного контракта, затем подготовить явный Colab preflight checklist.
4. Продолжать записывать последующие сообщения и существенные действия в новые разделы этого журнала.


## 39. Метаданные генеративной оценки и привязка к точным датасетам — 2026-12-22

### Точное сообщение пользователя
«- Хорошо, продолжай работу над языковой моделью»

### Продолжение работы
- Проверен статус CI #749: run `51014229901`, commit `35aaa08ccf4c3097d129a8fa3414ba2f83915cf702c70292206fc0681611c1f1`, итог `success`. Исправление сериализации notebook подтвердилось полным успешным validation workflow.
- Повторно просмотрены Colab notebook, `train.py`, `audit_bundle.py`, package audit tests и SFT training tests.
- Найден следующий пробел воспроизводимости: генеративный evaluator сохранял оценки 24-case holdout, но не включал SHA-256 evaluation/training JSONL и не записывал model ID/revision/provenance в итоговый JSON. Notebook проверял число cases и `quality_claim_eligible=false`, но не мог подтвердить, что результаты относятся к тем самым bytes датасетов из `RUN_CONTEXT`.

### Исправления
- В `neuro-core-n1/scripts/evaluate_generation.py` добавлен `attach_run_metadata`: результат теперь содержит `evaluation_dataset_sha256`, `training_dataset_sha256`, `model_id`, `requested_model_revision`, `evaluation_ai_reviewed=true`, `evaluation_reviewed=false`, `prediction_source`.
- Добавлен тест, проверяющий точные SHA-256 обоих JSONL, закреплённые model/revision и provenance-флаги, сохраняя `quality_claim_eligible=false`.
- Colab notebook теперь проверяет dataset hashes и provenance отдельно для baseline generation и post-SFT generation. Для baseline закреплён исходный model ID/revision; для post-SFT ожидается локальный checkpoint и `requested_model_revision=null`.
- Notebook regression test проверяет наличие этих hash assertions.

### Коммиты
- `ab230fdb2a4692e8bca1b8abffdb639a0d58599c2c4ddc9d9730fd200206933b` — initial generation metadata.
- `ff1e93ebc6fad530b262bc4765da7a9b63c8d1d2e3c2b93130652cdbb7476f0f` — shared metadata helper.
- `4d211c48801c65c2e826a5811dadb15a62ca92a5d3e3174173805712adb0d4f5` — metadata unit test.
- `2cf18be751bb4fc1bed0e1b67cb54ce6ff9f6c7f666461e46799aaf1fa21bff3` — notebook baseline/post-SFT hash/provenance assertions.
- `9e5f6aa3f520e88e9e56ee29f09b0a4785144b27a8877311a664965975b8b6dd` — notebook regression assertions.

### CI status на момент записи
- CI #749 — SUCCESS.
- CI #750 (commit `ab230fd`) — SUCCESS.
- CI #751 (commit `ff1e93e`) — SUCCESS.
- CI #752 (commit `4d211c4`) — SUCCESS; CI #753 (commit `2cf18be`) — SUCCESS; CI #754 (commit `9e5f6aa`) — SUCCESS. Все тесты генеративных метаданных и notebook hash/provenance gates прошли.

### Ограничения и следующие шаги
- Изменения только в `feature/core-evolution`; `main`/Production не затрагивались, merge не выполнялся.
- Не запускались Colab, GPU, обучение, скачивание model weights или inference.
- После завершения CI проверить, что notebook assertions соответствуют evaluator output. Продолжить проверку package reload/metadata и quantization benchmark preparation. Текущая готовность к Colab остаётся НЕ ГОТОВА.


### Подтверждение CI после раздела 39
- GitHub Actions #752, #753 и #754 завершились с `success`; последние изменения evaluator и notebook regression tests прошли validation workflow.
- Сравнение веток на момент записи: feature/core-evolution ahead 147, behind 0; main SHA `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b`. Merge не выполнялся.


## 40. Строгое сравнение генерации baseline и post-SFT — 2026-12-22

### Точное сообщение пользователя
«- Хорошо, продолжай работу над языковой моделью»

### Продолжение работы
- Повторно проверены HEAD ветки `feature/core-evolution`, журнал и последние GitHub Actions. На старте этого этапа HEAD был `c2f079bcfc229a379d67d15de11044cd94cbe46dae6c48013e32d13776b3d28d`; CI #750–#754 завершились успешно.
- Обнаружен пробел в исследовательском pipeline: baseline generation и post-SFT generation сохранялись раздельно и привязывались к SHA-256 датасетов, но отдельного fail-closed отчёта, вычисляющего разницу метрик и запрещающего сравнение разных входных данных, не было.
- Добавлен `neuro-core-n1/scripts/compare_generation_runs.py`. Сравнение проверяет AI-reviewed provenance и запрет quality claim, валидность метрик, одинаковые SHA-256 train/eval JSONL, число кейсов и полный набор полей. Рассчитываются delta для schema-valid rate, каждого поля и confidence MAE. Несовпадение данных или метрик отклоняет сравнение.
- Добавлен `neuro-core-n1/tests/test_compare_generation_runs.py`: проверены расчёт delta, разные evaluation/training hashes, разное число кейсов, несовпадающие поля, drift provenance/quality claim и невалидные метрики.
- Colab notebook теперь запускает сравнение после baseline и post-SFT генеративных оценок, сохраняет `generation_comparison.json`, проверяет hash/provenance и добавляет результат в общий `run_manifest.json`.
- Добавлены notebook regression assertions, подтверждающие запуск сравнения и сохранение отчёта.
- При проверке кода найден и исправлен форматирующий дефект: сериализация отчёта должна завершаться настоящим newline, а не буквальной последовательностью обратный слеш+n. Исправление внесено отдельным commit.

### Коммиты этого этапа
- `4d2f346c53b754376fbbcea63d7a8d22bb5b31537ab8420181cac8fbbfe025c2` — добавить строгий same-holdout generation comparison.
- `25ea56a543a16fd5ed8b47a103ea7957d4baaec3cb6b429afbaff2a6ae7b8ae6` — добавить unit tests сравнения.
- `13b25ed07847a745968c69ca633b9e0695969fd2af3870ddf131cad46c14c4e7` — включить comparison report в Colab notebook и run manifest.
- `f5a88bb5ee5508f3f26a09989c13c5e8ea1187b11f9f6069274bd9bd13ecfa99` — добавить notebook regression assertions.
- `ae2df1d5531ac0de15060a079c5d77f06ac96b10ed19ee05a391092c13e41107` — исправить newline serialization comparison report.

### CI и состояние ветки
- GitHub Actions #755 (run `51031113490`, commit `4d2f346`) — SUCCESS.
- GitHub Actions #756 (run `51031145288`, commit `25ea56a`) — SUCCESS.
- GitHub Actions #757 (run `51031178402`, commit `13b25ed`) — SUCCESS.
- GitHub Actions #758 (run `51031204432`, commit `f5a88bb`) — SUCCESS. GitHub Actions #759 (run `51031248536`, commit `ae2df1d`, newline serialization fix) — SUCCESS; исправленный скрипт сравнения прошёл полный validation workflow.
- Последнее сравнение с main: feature/core-evolution ahead 153, behind 0; main SHA `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b`. Main/Production не менялись, merge не выполнялся.

### Ограничения
- Сравнение предназначено для исследовательской регрессии на синтетическом AI-authored/AI-reviewed holdout из 24 кейсов. Оно не подтверждает независимое качество, реальную обобщающую способность или автономность модели.
- Colab/GPU, обучение, загрузка весов и реальный inference не запускались. Никаких фактических baseline/post-SFT чисел не получено.
- Готовность к Colab остаётся НЕ ГОТОВА до завершения статических проверок и отдельного разрешённого runtime-этапа.


## 41. Проверка повторной загрузки SFT checkpoint и токенизатора — 2026-12-22

### Точное сообщение пользователя
«Хорошо продолжай работу над языковой моделью, не забывай вести запись всех сообщений в нейро Кор чат континитле лог, когда все будет готово к обучению в колаб не забудь сообщить»

### Выполненная работа
- Продолжена работа только в `feature/core-evolution`; `main` и Production не изменялись.
- Добавлен `neuro-core-n1/scripts/verify_checkpoint_reload.py`: fail-closed проверка metadata, наличия root-level config/tokenizer/weights, SHA-256 сохранённого tokenizer, безопасного относительного пути к best checkpoint, policy выбора по минимальному validation loss.
- Скрипт загружает модель и токенизатор только локально (`local_files_only=True`), затем проверяет соответствие размеров словаря/embedding/head, stop token IDs и context limit данным из training metadata.
- Отчёт включает `reload_verified=true` только после успешной фактической загрузки и проверки; `quality_claim_eligible=false` сохраняется.
- Добавлен `neuro-core-n1/tests/test_verify_checkpoint_reload.py`: покрыты полный package/hash preflight, повреждённый tokenizer hash, выход checkpoint path за пределы пакета и проверка метаданных после загрузки.
- Colab notebook запускает reload audit после package audit и до baseline/post-SFT оценки; сохраняет `checkpoint_reload_audit.json`. Файл автоматически попадает в общий hash manifest.
- Добавлены notebook regression assertions для обязательного reload gate.
- Первичная проверка helper выявила несоответствие между ожидаемыми полями compatibility report и фактическим контрактом `validate_model_tokenizer_compatibility`; helper приведён к фактическому контракту (input_embeddings/output_vocabulary).

### Коммиты и CI
- `13ab6917c4534bccfbf9a945b1753c79092115620aab94ae1d5f0484ed7d3517` — добавить reload audit.
- `e48d766ca4dd6773a3e6cb470da66cb3e0c90fd46da18e08d0aa52000074ef6f` — выровнять compatibility check с действующим контрактом.
- `ba09abab544c79658d3ff9aef5f9ca5029bc160e2aaec9d251deb733d1402625` — добавить reload gate в Colab notebook.
- `e70c925e4c4f05d82f6679484fb03137457147fd3b34a750fbbf6f804f751f63` — добавить notebook regression assertions.
- GitHub Actions #760 (run `51038080672`, commit `13ab691`) — SUCCESS.
- GitHub Actions #761 (run `51038106156`, commit `e48d766`) — SUCCESS; #762 (run `51038128938`, commit `ba09aba`) — SUCCESS; #763 (run `51038151320`, commit `e70c925`, notebook regression assertions) — SUCCESS.
- Последнее сравнение с main до текущих коммитов: feature branch была ahead 156, behind 0. Новое сравнение будет обновлено после завершения CI.

### Ограничения
- Reload audit пока не исполнялся на реальном Colab checkpoint: скрипт и notebook gate подготовлены, но GPU runtime/SFT не запускались.
- Успешный CI подтверждает статические тесты/контракты, но не реальную загрузку весов, совместимость runtime или качество модели.
- Colab readiness пока НЕ подтверждена; сообщить пользователю о готовности только после закрытия оставшихся проверок и выполнения необходимых preflight gates.


### Следующий подготовительный этап: протокол квантования
- Добавлен `neuro-core-n1/research/2026-12-22-quantization-benchmark-protocol-v1.md`.
- Зафиксированы сравниваемые варианты: исходный unquantized reference, INT8 и 4-bit; каждый должен происходить из одного и того же pinned checkpoint/tokenizer.
- Определены измерения размера пакета, веса, RAM/VRAM, загрузки, time-to-first-token, tokens/sec, end-to-end latency и регрессии структурированного поведения.
- Установлено, что runtime-only quantization не считается self-contained deployable package; измерения нельзя заменять теоретическими оценками.
- 200–300 MB остаётся целевым ориентиром, а не достигнутым или гарантированным размером.
- Квантование и загрузка весов не запускались. Реальные измерения будут возможны только после Colab checkpoint и последующего device/runtime теста.
- CI #761, #762 и #763 — SUCCESS. Журнал обновлён после завершения #763.


## 42. Аудит полноты диалога и усиление provenance checkpoint — 2026-12-22

### Точное сообщение пользователя
«Хорошо продолжай работу над языковой моделью, вести запись всех сообщений в нейро Кор чат континитле лог нужно те только моих сообщений но и твоих ответов, сверь все доступные сообщения из этого чата с нашим нейро Кор чатом, все ли там записано»

### Ответ ассистента — полный текст
Проверил журнал и сверил его с сообщениями, которые доступны мне в текущем контексте этого чата.

**Итог: нет, пока не все сообщения записаны дословно.** В журнале есть разделы 1–41 с важной историей, точными цитатами там, где они сохранились, и краткими пересказами многих ответов ассистента. Сам журнал честно предупреждает, что это реконструкция: часть прежних сообщений недоступна дословно. Поэтому подтвердить полное совпадение всей переписки или восстановить отсутствующие ответы слово в слово я не могу.

Я также перепроверил последние технические записи:
- GitHub Actions #764 завершился успешно.
- feature/core-evolution опережает main на 164 коммита и отстаёт на 0; main не менялся.
- В разделе 41 уже записана твоя последняя просьба и выполненные технические работы, но ответы ассистента в основном представлены краткими пересказами, а не полными текстами.

Во время аудита обнаружил следующий пробел в проверке checkpoint: reload-аудит подтверждает существование каталога лучшего checkpoint и отдельно проверяет экспортированный пакет, но пока не доказывает криптографически, что веса в корне экспортированного пакета в точности совпадают с весами выбранного лучшего checkpoint. Это нужно закрыть до Colab preflight.

С этого сообщения буду записывать обе стороны диалога: точный текст твоего сообщения и полный текст моего ответа, когда он доступен в текущем ходе; технические действия, коммиты и проверки — отдельными пунктами. Старые недоступные ответы не буду выдавать за дословные: оставлю их помеченными как пересказы.

### Сверка журнала с доступным контекстом
- Прочитан актуальный NEURO_CORE_CHAT_CONTINUITY_LOG.md из feature/core-evolution, включая разделы 1–41 и последние записи 39–41.
- В документе присутствуют точные пользовательские цитаты для ряда сообщений, но значительная часть ответов ассистента сохранена как краткие пересказы. В самом документе есть предупреждение о реконструированном характере журнала и о недоступности части промежуточных сообщений.
- Поэтому полноту дословной переписки подтвердить нельзя. Доступный контекст текущего чата не содержит полного текста всех прежних реплик ассистента и пользователя; отсутствующий текст не реконструируется как цитата.
- Начиная с этого раздела принят формат: точная пользовательская реплика + полный текст ответа ассистента, если он доступен в активном ходе, затем отдельно технические действия/результаты/ограничения.

### Проверки репозитория и CI
- GitHub Actions #764, run ID 51038305041, commit fdad833ff51e75061459e2f39061b56b0a9d26cb7c51e22875d970e1d3a36adb — SUCCESS.
- Сравнение main...feature/core-evolution: ahead 164, behind 0. main SHA: e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665. Main/Production не изменялись, merge не выполнялся.

### Новый технический вывод аудита
- Сверены train.py, verify_checkpoint_reload.py, sft_encoding.py и audit_bundle.py.
- Найден незакрытый provenance-пробел: train.py проверяет наличие файлов весов в выбранном best-checkpoint и затем вызывает trainer.save_model(output_dir), но metadata/reload audit не связывают SHA-256 весов best-checkpoint с SHA-256 весов экспортированного root package.
- verify_checkpoint_reload.py проверяет, что best-checkpoint directory существует, и отдельно загружает root package, однако не доказывает, что root weights являются тем же самым выбранным checkpoint. Следующий инженерный шаг — добавить hash binding и fail-closed regression tests до Colab.
- Это статический вывод по коду; реальный checkpoint/Colab runtime не запускались.
- Подготовка к Colab остаётся НЕ ГОТОВА.


### Продолжение инженерной работы после сверки журнала
- В `neuro-core-n1/scripts/train.py` добавлена проверка SHA-256 весов: после `trainer.save_model(output_dir)` вычисляются хеши веса выбранного best-checkpoint и веса экспортированного пакета; training завершается ошибкой, если имена формата или хеши не совпадают.
- В training metadata добавлены `best_checkpoint_weights_sha256` и `exported_weights_sha256`.
- В `neuro-core-n1/scripts/verify_checkpoint_reload.py` добавлены fail-closed проверки: оба каталога должны содержать ровно один поддерживаемый корневой файл весов, формат и SHA-256 должны совпасть, а оба значения должны соответствовать metadata.
- В `neuro-core-n1/tests/test_sft_training_configuration.py` добавлены regression assertions на hash binding и отказ при расхождении экспортированных весов.
- Коммиты: `fd85219a6afb6032e29a890af542181531df59f5f3b328d65d0b109935966292`, `0c24436e1a2c78f7cf8d908e3e2eb60617fcc2670c873067b1ddb5942fa0c18c`, `6c49e4e9cd664133d9b848b12f3adb13afca3873664fe32e60f1c6c14f0d5abc`, `6a5c9036bbc3fbef3959a51b8301f5e36d98600effbc9688f60eb0770c1b6bfd`.
- CI #765 (run `51039081819`) — in progress; #766–#768 — queued на момент записи. Успешное прохождение новых проверок пока не подтверждено.
- Сравнение после изменений: feature/core-evolution ahead 169, behind 0; main SHA остаётся `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`.
- Colab/GPU/обучение не запускались; готовность к Colab остаётся НЕ ГОТОВА до успешного CI и runtime preflight.

### Итог CI для hash binding
- CI #765 (run `51039081819`, commit `fd85219`) — SUCCESS.
- CI #766 (run `51039089275`, commit `0c24436`) — SUCCESS.
- CI #767 (run `51039094700`, commit `6c49e4e`) — FAILURE только из-за regression assertion, который ожидал старую формулировку ошибки и не совпадал с новым точным сообщением. Ошибка не была в логике hash binding; полный job log просмотрен.
- Assertion исправлен отдельным commit `6a5c9036bbc3fbef3959a51b8301f5e36d98600effbc9688f60eb0770c1b6bfd`.
- CI #768 (run `51039111584`, commit `6a5c903`) — SUCCESS. Hash-binding implementation, reload audit и обновлённый тест прошли validation workflow.
- Это подтверждает тестируемый контракт в CI, но не реальное обучение или экспорт checkpoint в Colab. Runtime verification всё ещё впереди.


### Полный текст следующего ответа ассистента
Проверка показала: **не вся переписка сохранена дословно**. В журнале уже есть разделы 1–41 и важная логика проекта, но многие старые ответы ассистента записаны пересказами. Это честно отмечено в самом документе. Полностью восстановить недоступные дословные сообщения из текущего контекста я не могу.

Я добавил раздел 42 с твоим точным сообщением, полным текстом моего ответа и результатом сверки. Дальше буду фиксировать обе стороны: твоё сообщение и мой полный ответ, а затем отдельную запись технической работы.

**По языковой модели:** нашёл и закрыл пробел в provenance checkpoint. Теперь обучение должно сравнить SHA-256 весов лучшего checkpoint с экспортированными весами; reload-аудит повторно проверяет оба хеша и их совпадение. CI #765 и #766 прошли, #767 выявил только устаревшее ожидание текста ошибки в тесте; после исправления CI #768 прошёл успешно.

Изменения находятся только в feature/core-evolution. main не менялся, слияния не было. Colab и обучение не запускались; готовность к Colab пока не подтверждена — ещё нужны runtime-проверки.


## 43. Усиление reload-аудита и отдельные integrity-тесты — 2026-12-22

### Точное сообщение пользователя
«Хорошо, продолжай работу над языковой моделью»

### Ответ ассистента — полный текст
Продолжаю работу в `feature/core-evolution`, не затрагивая `main` и Production.

В ходе следующего аудита усилил проверку экспортированного checkpoint: SHA-256 теперь вычисляется потоково, а не чтением всего файла весов в память; reload-аудит отклоняет symlink для checkpoint-каталога, файлов весов и tokenizer, а также требует корректный формат SHA-256 у metadata. Добавил отдельный тестовый модуль с проверками корректного пакета, подмены весов, неверных хешей, выхода пути за каталог, symlink и изменения tokenizer.

CI для этих изменений запущен: #769 и #770 пока выполняются/ожидают. Поэтому пока не объявляю этот этап полностью прошедшим. Colab не запускал, веса модели не скачивал и обучение не начинал. Подготовка к Colab ещё не завершена.

### Выполненная работа
- Продолжен аудит только в `feature/core-evolution`; `main` и Production не изменялись.
- `neuro-core-n1/scripts/verify_checkpoint_reload.py`: добавлены потоковый SHA-256 (`sha256_file`), проверка формата хешей, отказ от symlink для checkpoint directory, весов и tokenizer, проверка существования корня пакета.
- Добавлен `neuro-core-n1/tests/test_verify_checkpoint_reload.py`: семь тестов на корректный пакет, изменение экспортированных весов, изменение metadata hash, некорректный training hash, path traversal, symlink весов и изменение tokenizer.
- Коммиты: `1a9c5970d6c6d7781cb1ce9e2215bfe7e370a5a2e3c7aae4bc60b301a5089112` (reload hardening), `285d8af6e929aee00869557749d65fc794e8f0536fb895a90f4adfd938b586d9` (tests).
- CI #769 run `51040105445` — in progress; CI #770 run `51040132666` — queued на момент записи. Результат новых тестов ещё не подтверждён.
- Предыдущий CI #768 — SUCCESS.
- Colab/GPU не запускались, обучение и скачивание весов не выполнялись; готовность к Colab пока НЕ ПОДТВЕРЖДЕНА.

### Продолжение аудита после раздела 43

#### Полный текст ответа ассистента
Продолжаю аудит контрольной точки и упаковки. В `verify_checkpoint_reload.py` добавил потоковое вычисление SHA-256, строгую проверку формата хешей и отказ от symlink для checkpoint-каталога, весов и tokenizer. Добавил отдельные семь integrity-тестов. CI #769 уже прошёл; #770 ещё выполняется.

Дополнительно перенёс потоковый расчёт хешей и symlink-защиту в `train.py`, чтобы обучение не загружало целый файл весов в RAM только ради SHA-256 и не принимало symlink-файлы в выбранном checkpoint или экспортируемом пакете. Для этого последнего изменения CI #771 поставлен в очередь.

Работа остаётся в `feature/core-evolution`; `main` и Production не менялись. Colab, GPU-тренировка и скачивание весов не запускались. Готовность к Colab пока не подтверждена.

#### Дополнительные изменения
- CI #769 (`51040105445`) — SUCCESS для reload-audit hardening.
- CI #770 (`51040132666`) — in progress на момент проверки; содержит новый тестовый модуль `test_verify_checkpoint_reload.py`.
- В `neuro-core-n1/scripts/train.py` добавлен потоковый SHA-256 helper; хеши best-checkpoint weights, exported weights и tokenizer больше не требуют `read_bytes()` для полного файла.
- Training script теперь исключает symlink-файлы из inventory весов и отказывает при symlink best-checkpoint directory.
- Коммит `844c9f903e628ba0b370d3873196a41d8caf3fdfd160b135e8bdb0bd6f5df6bc`; CI #771 (`51040198778`) queued на момент записи.
- Текущий compare: ahead 176, behind 0 относительно main. Main SHA `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b`; merge не выполнялся.
- Colab не запускался; runtime verification остаётся обязательной перед объявлением готовности.


## 44. Проверка symlink-путей и потокового хеширования датасета — 2026-12-22

### Точное сообщение пользователя
«Хорошо, продолжай работу над языковой моделью»

### Ответ ассистента — полный текст
Продолжаю разработку в `feature/core-evolution`. Проверил результаты предыдущего этапа: **CI №769, №770 и №771 завершились успешно**. Проверки целостности checkpoint и защита от подмены весов прошли.

Сейчас проверяю согласованность метаданных обучения, сохранённой модели и процедуры повторной загрузки. `main` и Production не затрагиваю; Colab и обучение пока не запускаю.

В текущем аудите выявил дополнительную тонкость: проверка symlink после `Path.resolve()` недостаточна, потому что разрешённый путь уже не сохраняет информацию о том, что исходный путь был символической ссылкой. Усилил проверки до разрешения пути и добавил regression tests. Также заменил чтение training dataset целиком в память ради SHA-256 на потоковый расчёт.

### Выполненная работа
- CI #769 (run `51040105445`) — SUCCESS.
- CI #770 (run `51040132666`) — SUCCESS.
- CI #771 (run `51040198778`) — SUCCESS.
- В `verify_checkpoint_reload.py` теперь проверяется, что исходный checkpoint root не является symlink, путь best checkpoint относительный, и ни один компонент этого пути не является symlink до вызова `resolve()`.
- В `train.py` добавлен отказ от symlink output directory и исходного best-checkpoint path; SHA-256 training dataset теперь вычисляется потоково через общий helper.
- В `test_verify_checkpoint_reload.py` добавлены тесты на symlink checkpoint root и symlink промежуточного компонента пути.
- Коммиты:
  - `d3f8447d77965950e3c4c91b64839481e175324e11455f1463b0df5c7c9089a7` — root/path symlink hardening.
  - `314581b1c0886d6ae03fbcf699160bf9f2ffbe0f7ecc2e579fec68d0ad76c244` — training path checks and streaming dataset hash.
  - `5a03ee51a99918068d40ec023aa26e3478818350f89f8539421d99c8795a7e29` — regression tests.
- CI #772 (run `51041935582`) — IN_PROGRESS; #773 (run `51041942901`) и #774 (run `51041966522`) — QUEUED на момент записи.
- Сравнение веток до последних трёх коммитов: feature ahead 177, behind 0; main SHA остаётся `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`. После трёх коммитов ожидаемое опережение — 180, требуется повторная проверка.
- Colab, GPU-тренировка и скачивание весов не запускались. Готовность к Colab НЕ ПОДТВЕРЖДЕНА.


## 45. Завершение symlink-аудита и усиление проверки пакета — 2026-12-22

### Точное сообщение пользователя
«Продолжай работу над языковой моделью»

### Предыдущий ответ ассистента — полный текст
Продолжаю аудит контрольной точки и упаковки. В `verify_checkpoint_reload.py` добавил потоковое вычисление SHA-256, строгую проверку формата хешей и отказ от symlink для checkpoint-каталога, весов и tokenizer. Добавил отдельные семь integrity-тестов. CI #769 уже прошёл; #770 ещё выполняется.

Дополнительно перенёс потоковый расчёт хешей и symlink-защиту в `train.py`, чтобы обучение не загружало целый файл весов в RAM только ради SHA-256 и не принимало symlink-файлы в выбранном checkpoint или экспортируемом пакете. Для этого последнего изменения CI #771 поставлен в очередь.

Работа остаётся в `feature/core-evolution`; `main` и Production не менялись. Colab, GPU-тренировка и скачивание весов не запускались. Готовность к Colab пока не подтверждена.

### Точное сообщение пользователя текущего хода
«Продолжай работу над языковой моделью»

### Ответ ассистента — полный текст
Продолжаю разработку в `feature/core-evolution`. Проверил результаты предыдущего этапа: **CI №769, №770 и №771 завершились успешно**. Проверки целостности checkpoint и защита от подмены весов прошли.

Сейчас проверяю согласованность метаданных обучения, сохранённой модели и процедуры повторной загрузки. `main` и Production не затрагиваю; Colab и обучение пока не запускаю.

В текущем аудите выявил дополнительную тонкость: проверка symlink после `Path.resolve()` недостаточна, потому что разрешённый путь уже не сохраняет информацию о том, что исходный путь был символической ссылкой. Усилил проверки до разрешения пути и добавил regression tests. Также заменил чтение training dataset целиком в память ради SHA-256 на потоковый расчёт.

### Выполненная работа
- CI #769, #770, #771, #772, #773 и #774 — SUCCESS.
- В `verify_checkpoint_reload.py` добавлена проверка symlink для исходного checkpoint root и каждого компонента пути к best checkpoint до `resolve()`; абсолютные пути checkpoint запрещены.
- В `train.py` добавлены проверки symlink для output directory и best checkpoint path; SHA-256 training dataset считается потоково.
- В `audit_bundle.py` обнаружен аналогичный риск: package root проверялся через `is_dir()`, но сам мог быть symlink. Добавлен отказ от symlink package root до обхода содержимого.
- В `test_audit_bundle.py` добавлен regression test для symlink package root.
- Коммиты:
  - `d3f8447d77965950e3c4c91b64839481e175324e11455f1463b0df5c7c9089a7`
  - `314581b1c0886d6ae03fbcf699160bf9f2ffbe0f7ecc2e579fec68d0ad76c244`
  - `5a03ee51a99918068d40ec023aa26e3478818350f89f8539421d99c8795a7e29`
  - `848de34c71a534fe5c5dd84420082e6651c2b57f0473ce7947c2f0052fc369aa`
  - `0217ea17cbab2f6495965c5596891753bd8517b0ba6d5072ad1a89ea0b4d4768`
- CI #775 (run `51042978223`) — QUEUED на момент записи; новый package-root тест ещё не подтверждён.
- Colab, GPU-тренировка и скачивание весов не запускались. Готовность к Colab НЕ ПОДТВЕРЖДЕНА.


## Раздел 46 — Продолжение разработки языковой модели

### Сообщение пользователя
«Хорошо, продолжай работу над языковой моделью»

### Ответ ассистента
Проверка подтвердила, что CI **№775 и №776 завершились успешно**. Защита упаковки от символической ссылки на корневой каталог теперь проходит автоматические тесты.

Нашёл следующий участок для усиления: проверка отдельных путей уже есть, но нужно закрыть возможность подмены через символическую ссылку в одном из родительских каталогов. Проверяю это до перехода к воспроизводимости обучения.

### Выполненные изменения
- В `neuro-core-n1/scripts/train.py` добавлена проверка каждого компонента абсолютного пути выходного каталога и лучшего checkpoint до разрешения пути. Символическая ссылка в любом родительском компоненте теперь отклоняется.
- В `neuro-core-n1/scripts/verify_checkpoint_reload.py` добавлена аналогичная проверка для корня пакета; проверка CLI теперь выполняется до `resolve()`, чтобы исходная ссылка не терялась.
- Добавлен тест, который передаёт корень checkpoint через символическую ссылку в родительском каталоге.
- Изменения сохранены в ветке `feature/core-evolution`:
  - train.py: `967b9c9bde5424b568ac5efe20e009356648871315384d74e5247ded4917101b`
  - verify_checkpoint_reload.py: `da03678949623c9d57b6463aa8e513d9af4d79f1e947575006d241c797ea501f`
  - test_verify_checkpoint_reload.py: `1d23a7acbe73f8ef1286cd79add324c9b50f3ecd6de0eac0df3dd5d6cdba8408`

### Проверки
- CI №775 и №776: SUCCESS.
- CI №777 и №778: QUEUED на момент записи; результат пока не подтверждён.
- Обучение, загрузка весов и запуск Colab не выполнялись.
- Готовность к Colab training пока не подтверждена.


## Раздел 47 — Восстановление контекста и продолжение аудита SFT — 2026-12-22

### Точное сообщение пользователя
«Хорошо, прочитай нейро Кор чат Конти он лог, восстонови логику нашего диалога и продолжай работу над языковой моделью»

### Ответ ассистента — промежуточное сообщение
Я прочитал `NEURO_CORE_CHAT_CONTINUITY_LOG.md` в репозитории и сверил его с историей ветки. Логику нашего проекта восстановил.

**Главное, что сохраняю из предыдущих решений:**

- Мы создаём именно генеративную языковую модель NEURO CORE, а не пытаемся выдать классификатор N1 за готовую языковую модель.
- Модель должна постепенно перейти от выполнения восьми базовых задач к самостоятельной постановке целей, планированию, выбору действий, оценке результатов и расширению компетенций.
- AI может создавать и проверять обучающие примеры. Но происхождение данных должно оставаться честно обозначенным: AI-проверка не называется человеческой.
- Безопасность действий обеспечивает отдельный проверяющий контур, а не сама модель.
- Все изменения продолжаем в `feature/core-evolution`. `main`, Production и исходные/recovery-ноутбуки не трогаем.
- Colab и обучение не запускаем до завершения подготовки и отдельного согласования.

Нашёл и важное расхождение с предыдущим отчётом: **CI №778 и №779 не прошли, а завершились ошибкой**. Поэтому нельзя считать проверку родительских symlink-путей законченной. Сейчас разбираю причины по журналам CI, прежде чем продолжать аудит.

### Разбор CI №778–№784
- CI №778 (run `51043377521`) и №779 (run `51043385323`) завершились FAILURE из-за одного и того же устаревшего ожидания текста ошибки в тесте `test_symlinked_checkpoint_root_is_rejected`. Реальная проверка корректно отклоняла symlink; assertion ожидал прежнюю формулировку `root directory must not be a symlink`, тогда как валидатор выдавал `checkpoint root path contains a symlink`.
- Исправлен только текст ожидания теста. Commit `4c3fe4d8430ffaf2d271635ed4b0aa23d58d27ff34a9f1eb152adb97423fca70`; CI №780 SUCCESS.
- Обнаружено, что package audit отклонял symlink самого корня, но не symlink в родительском компоненте. Добавлена проверка всех компонентов абсолютного пути до обхода каталога: `neuro-core-n1/scripts/audit_bundle.py`, commit `80ae4ea593397d3018ec02e508a43f5218d9b2a0870f9a3bde23248a9d5562ac`.
- Добавлен тест для symlink родительского каталога package root и согласовано сообщение assertion. Commit `92f9766af3942f9bc6054f094f0db8937fd9f959cf7b68fd7f4d6b7a054ccbec`; CI №782 SUCCESS.
- CI №781 FAILURE был вызван тем, что запуск начался на промежуточном коммите изменения скрипта до следующего коммита с обновлённым тестом; лог показал только старое ожидание текста ошибки. Последующий CI №782 на согласованной паре скрипт+тест прошёл.
- При аудите `train.py` обнаружено, что проверка symlink output directory выполнялась только после `trainer.train()`, то есть уже после того, как Trainer мог начать создавать файлы. Проверка перенесена в preflight до загрузки модели и до создания Trainer; добавлен отказ, если существующий output path не является каталогом. Commit `fbc8e667ab01b5964435971c545a0e0c83c9021754bcc16c11f844b7310eadb2`.
- Добавлен AST regression test, гарантирующий, что preflight выполняется до загрузки модели и запуска обучения. Commit `a5e3f568670d0b47fd50901aa6c7bd56450d2ed0570d34c3ba105884abdfaa02`; CI №784 SUCCESS.
- CI №783 для изменения `train.py` всё ещё IN_PROGRESS на момент обновления журнала; его результат не объявляется.
- Ветка `feature/core-evolution`: ahead 193, behind 0 относительно `main`. SHA `main` остаётся `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`. `main` и Production не изменялись.
- Colab/GPU, загрузка весов и обучение не запускались. Готовность к Colab остаётся НЕ ПОДТВЕРЖДЕНА.

### Ответ ассистента — полный текст заключительного сообщения
Прочитал журнал и восстановил ход работы. В нём сохранены исходные решения проекта, архитектура генеративного SFT-пути, происхождение обучающих данных, защитные ограничения и история последних технических этапов. Старые записи, которые изначально были пересказами, не выдаю за дословную переписку.

**Что исправлено в этом продолжении:**
- Уточнено падение CI №778–№779: это было несовпадение текста assertion с фактическим сообщением валидатора, а не отказ самой защиты symlink.
- Package audit теперь проверяет символические ссылки не только на корне пакета, но и во всех родительских компонентах пути.
- Проверка output directory в `train.py` перенесена на этап preflight — до загрузки модели и до того, как Trainer сможет писать checkpoint-файлы.
- Добавлены regression-тесты для этих случаев.

**CI:** №780 и №782 — SUCCESS; №784 — SUCCESS. №781 завершился из-за старого ожидания текста ошибки в тесте. №783 ещё выполняется, поэтому результат preflight-изменения в `train.py` пока ожидает подтверждения.

Ветка опережает `main` на **193 коммита**, отставание — 0. SHA `main` не изменился. Все изменения остались в `feature/core-evolution`.

Следующий этап — дождаться CI №783, затем продолжить проверку воспроизводимости SFT: закреплённые версии модели и токенизатора, версии библиотек, конфигурация обучения, метаданные checkpoint, baseline/post-SFT генеративная оценка и целостность итогового пакета.

Colab и обучение не запускались. **К Colab пока не готово.** Я продолжу подготовку и сообщу о готовности только после подтверждения всех обязательных проверок.


### Дополнение к разделу 47 — итог CI после записи журнала
- После предыдущего обновления CI №783 (run `51046363854`, commit `fbc8e667`) завершился SUCCESS. Таким образом, preflight-проверка output directory в `train.py` подтверждена CI.
- CI №784 (run `51046371814`, commit `a5e3f568`) также SUCCESS: новый тест подтверждает, что проверка пути выполняется до загрузки модели и создания Trainer.
- После обновления самого continuity log в последних 5 workflow runs новый запуск для commit журнала не отображался; поэтому отдельный CI для этого commit не заявляется.


## Раздел 48 — Полнота метаданных воспроизводимости SFT — 2026-12-22

### Точное сообщение пользователя
«Хорошо, продолжай работу»

### Ответ ассистента — промежуточный текст
Продолжил аудит и нашёл важный пробел: раньше обучение сохраняло версии основных библиотек, но не полный состав программного окружения и не всю фактическую конфигурацию Trainer. Это затрудняло бы точное повторение эксперимента.

Усилил воспроизводимость:

- В метаданные теперь записываются версии установленных Python-пакетов.
- Фиксируются версия PyTorch, CUDA, cuDNN и характеристики GPU.
- Сохраняются параметры `TrainingArguments`, состояние Trainer и лучший checkpoint.
- Записываются идентификаторы примеров, попавших в обучающую и проверочную выборки.
- В Colab-ноутбук добавлены проверки наличия этих данных.

Это не означает, что обучение уже воспроизводилось на GPU: мы пока проверяем саму процедуру и полноту фиксации условий эксперимента.

### Изменения
- `neuro-core-n1/scripts/train.py`, commit `004a2918073fe66dc8209ffa68d8e0d92ec83d14dca0575b82158c2c7f3f49b7`: метаданные включают полный перечень установленных дистрибутивов, версию Python/платформы, PyTorch/git build, Transformers/Datasets/Accelerate, CUDA/cuDNN, характеристики каждого GPU, флаги детерминизма/TF32, фактический `TrainingArguments.to_dict()`, состояние Trainer, best metric/checkpoint, training/validation case IDs.
- `neuro-core-n1/tests/test_sft_training_configuration.py`, commit `9a24cef61104fc5f2ae040e0c3727130d1f4e2788ca42c7f18d274ddcf61331e`: добавлен тест, проверяющий наличие этих метаданных.
- `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`, commits `15b59391b940bc20abc9595dc8da563a96989c8f79e13cc761aa4851270ae3b7` и `f45816f9d4bef4a1f837399c9789c54b44b4fefddba4638a203fea5f05942586`: Colab workflow требует runtime package inventory, фактические training arguments, Trainer state, IDs разбиения, и сверяет версии Python/PyTorch с текущей средой; добавлен импорт platform.
- CI №785 SUCCESS для метаданных train.py; №786 SUCCESS для тестов; №787 SUCCESS для notebook assertions; №788 SUCCESS для полного validation workflow на актуальном notebook commit.
- Ветка `feature/core-evolution` ahead 200, behind 0; `main` SHA остаётся `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`. Main/Production не менялись.
- Ограничение воспроизводимости сохраняется: `torch>=2.2` в requirements намеренно не закрепляет конкретную сборку PyTorch, поскольку GPU wheels зависят от Colab runtime. Теперь фактическая версия и CUDA/GPU окружение фиксируются в каждом training metadata. Это даёт аудит среды, но ещё не доказывает побитовую повторяемость между разными GPU/драйверами.
- Colab/GPU обучение, скачивание весов, квантование и запуск симулятора не выполнялись. Реальный checkpoint, генеративные метрики и размер экспортированного пакета ещё не измерены.

### Ответ ассистента — полный текст заключительного сообщения
Продолжил работу над NEURO CORE. Закрыл обнаруженный пробел в фиксации условий SFT: теперь training metadata сохраняет полный перечень установленных пакетов, параметры фактического Trainer, состояние обучения, идентификаторы train/validation примеров и характеристики вычислительной среды (PyTorch, CUDA, cuDNN, GPU и настройки детерминизма).

Добавил тесты на контракт метаданных и проверки в Colab-ноутбук. CI №785–№788 завершились SUCCESS. Ветка опережает main на 200 коммитов, отставания нет; main SHA не менялся, Production не затронут.

Важная оговорка: PyTorch пока задан нижней границей, а не одной фиксированной версией из-за различий GPU runtime Colab. Фактическая версия и среда теперь записываются в каждом эксперименте, но побитовая воспроизводимость на разных GPU не доказана.

Следующий этап — продолжить аудит сопоставимости baseline/post-SFT генерации, зафиксировать одинаковые параметры декодирования и проверить полную цепочку метаданных, checkpoint reload и package audit. После этого отдельно оценить оставшиеся ограничения данных и независимой проверки.

Colab и обучение не запускались. Готовность к Colab пока не подтверждена.


## Раздел 49 — Сопоставимость baseline/post-SFT генерации — 2026-12-22

### Точное сообщение пользователя
«Хорошо продолжай работать»

### Ответ ассистента — промежуточный текст
Продолжил аудит генеративной оценки. Нашёл существенный пробел: baseline и post-SFT сравнивались по одним и тем же наборам данных и числу примеров, но сами параметры декодирования не сохранялись в отчётах и не проверялись сравнителем. Поэтому два результата могли выглядеть сопоставимыми, даже если фактически модель генерировала их в разных условиях.

### Выполненная работа
- `neuro-core-n1/scripts/evaluate_generation.py`, commit `86b450470a78579a4b634e195279f3e2043b4eb3620c106da0ad75afb9d01cc7`:
  - Добавлен контракт `generation.decode.v1`.
  - В каждый отчёт model-generation теперь записываются max input length, max new tokens, подтверждённый лимит контекста, детерминированный режим, число beams, repetition/length penalty, pad/stop token IDs, размер словаря токенизатора и SHA-256 полного словаря.
  - Значения декодирования, которые сохраняются в контракте, явно передаются в `model.generate`, а не оставляются неявными настройками по умолчанию.
  - Для заранее подготовленных predictions конфигурация остаётся null: такие отчёты нельзя выдать за полностью зафиксированный запуск модели.
- `neuro-core-n1/scripts/compare_generation_runs.py`, commits `1238be3a780f2229f893c67057b1dd4bc874e1511047ec1b30f074ab74d20a61` и `a8259d80b4de2ee5863b0a5b6f4449f5da645d37273f1045c37c629e1a6528f4`:
  - Сравнитель теперь требует полный валидный decode config в обоих отчётах.
  - Проверяет формат, типы, диапазоны, tokenizer SHA-256 и ограничения входного контекста.
  - Отвергает сравнение при любом различии параметров декодирования, включая tokenizer vocabulary fingerprint или stop token IDs.
  - Сохраняет согласованную конфигурацию в итоговом `generation_comparison.json`.
  - Проверка input cap отдельно учитывает, что фактическая длина каждого подготовленного prompt уже валидируется до генерации; она не ошибочно складывает максимальный cap и output budget как будто оба обязательно используются одновременно.
- `neuro-core-n1/tests/test_evaluate_generation.py`, commit `9c279fca7c7bf123f5fde1aa1fe90d284021bf8b5983e3b05164eb814817a85e`: тестирует конфигурацию, контекст, stop IDs и fingerprint токенизатора.
- `neuro-core-n1/tests/test_compare_generation_runs.py`, commit `0ae04859233c957e0b62c0853809ab5f810f88a224fb96e75a9231af719b33ad`: добавлены проверки несовпадающей конфигурации, отсутствующих полей и некорректного tokenizer hash.
- `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`, commit `5da93814e2333c1cd844ca00aac0f104b0ae8703a64f8189d07de5005b270ff5`: Colab workflow проверяет наличие и ожидаемые значения конфигурации baseline, требует точного равенства конфигурации post-SFT и сохраняет её в сравнительном отчёте.
- `neuro-core-n1/tests/test_ai_curated_notebook.py`, commit `41c711935ec8d2adeda88191ee0a10b60ab25ff30b0445e89aa8eeedfa4fdd4a`: добавлена регрессия, проверяющая parity assertions в ноутбуке.

### CI и состояние веток
- CI №789 SUCCESS — первоначальная реализация метаданных генерации.
- CI №794 SUCCESS — проверка сравнителя и полной цепочки после корректировки ограничения контекста.
- CI №795 SUCCESS — финальная версия notebook parity test и все проверки workflow.
- В промежуточных commits №790–№793 CI выявил ошибки в неполных промежуточных состояниях; они исправлены последующими commits, актуальные №794 и №795 завершились SUCCESS.
- Сравнение веток после изменений: `feature/core-evolution` ahead 208, behind 0.
- SHA `main` по-прежнему `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`. Main и Production не изменялись.

### Ограничения и следующий этап
- Код и CI подтверждают, что условия будущего baseline/post-SFT прогона будут записаны и сравниваться строго. Само сравнение ещё не запускалось: реальных baseline/post-SFT predictions и checkpoint нет.
- CI не доказывает, что удалённая базовая модель и будущий локальный checkpoint фактически выдадут одинаковый tokenizer fingerprint и stop token IDs; это будет проверено в Colab preflight и при реальном запуске.
- AI-authored synthetic holdout по-прежнему не является независимой человеческой проверкой качества.
- Colab/GPU обучение, загрузка весов, квантование и запуск симулятора не выполнялись. К Colab пока не готово.

### Ответ ассистента — полный текст заключительного сообщения
Продолжил работу над NEURO CORE и закрыл ещё один важный пробел в проверке генеративной модели.

Раньше baseline и post-SFT сравнивались на одинаковых наборах данных, но отчёты не фиксировали полный набор параметров генерации. Теперь каждый запуск модели сохраняет:
- максимальную длину входа и число новых токенов;
- лимит контекста модели;
- детерминированный режим и параметры декодирования;
- pad/stop token IDs;
- размер словаря токенизатора и его SHA-256 fingerprint.

Сравнитель теперь отклоняет результаты, если параметры декодирования или fingerprint токенизатора отличаются. В Colab-ноутбук добавлена проверка, что baseline и post-SFT используют одну и ту же конфигурацию. Также добавлены регрессионные тесты на отсутствие конфигурации, несовпадение параметров и повреждённый hash.

**CI №789, №794 и №795 завершились SUCCESS.** Ветка `feature/core-evolution` опережает `main` на 208 коммитов, отставания нет. SHA `main` не изменился; Production не затронут.

Важное ограничение: мы подтвердили корректность механизма фиксации и сравнения, но ещё не запускали реальную baseline/post-SFT генерацию. Совпадение tokenizer fingerprint и stop token IDs между базовой моделью и будущим checkpoint будет проверено уже в Colab. Данные оценки остаются AI-authored и не считаются независимой человеческой проверкой.

**Следующий этап:** проверить всю цепочку воспроизводимости от pinned model/tokenizer до итогового checkpoint: фактические runtime-версии, checkpoint reload, package audit, генеративные метаданные и manifest артефактов. После этого отдельно определить, какие проверки ещё блокируют Colab.

Colab и обучение не запускались. **К Colab пока не готово.**


## Раздел 50 — Полная фиксация целостности checkpoint-пакета — 2026-12-22

### Точное сообщение пользователя
«Хорошо продолжай работать»

### Ответ ассистента — промежуточный текст
Продолжил аудит цепочки воспроизводимости. Нашёл следующий пробел: checkpoint reload проверял совпадение весов и tokenizer.json, но не связывал хешами остальные файлы корневого экспортированного пакета, в частности config.json и tokenizer_config.json. Изменение такого файла могло остаться незамеченным, если отдельные проверки совместимости продолжали проходить.

### Выполненная работа
- `neuro-core-n1/scripts/train.py`, commit `ecbc6a812c99cfcf2583f065057ab73e6c38d1db510a10966ef2781e7c167be8`:
  - После сохранения модели и токенизатора формируется манифест всех корневых файлов пакета: относительное имя, точный размер в байтах и SHA-256.
  - Символические ссылки запрещаются.
  - Манифест записывается в `n1_training_metadata.json`; сам файл метаданных исключён из списка, чтобы не создавать циклический хеш.
- `neuro-core-n1/scripts/verify_checkpoint_reload.py`, commit `a56f04950dba1fe77e23821256209ed9f20ae3b7f3d99eacca0fc9c1b2c32585`:
  - Проверяется структура манифеста, уникальность имён, корректность размеров и SHA-256.
  - Сверяется точный набор корневых файлов: отсутствие, добавление или переименование файла приводит к отказу.
  - Каждый файл сверяется по размеру и SHA-256 до загрузки модели.
  - В отчёт reload audit добавляются количество файлов и карта их SHA-256.
- `neuro-core-n1/tests/test_verify_checkpoint_reload.py`, commit `11b7e9ad1f23f406ce1743c7df8655930ed9a88d31696fe8cce84677f987a118`, с последующей корректировкой ожиданий в commit `6ccea7ec6b0f211731ca4c5382fe23ea47041d91ad8169679eee0b7e0a341a06`:
  - Добавлены регрессии на изменение config.json, отсутствие и добавление файлов, дублирующиеся записи манифеста.
  - Ожидания tamper-тестов приведены к новому порядку проверок: теперь ранний отказ может исходить от общего package manifest, а не только от частного tokenizer/weight hash.
- `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`, commit `d98be18acbe29caf1707d55c65c58591a53c31e8fc7095ceebecdfe0afd06015`:
  - Colab workflow требует, чтобы reload audit подтвердил количество файлов и полный набор хешей из training metadata.
- `neuro-core-n1/tests/test_ai_curated_notebook.py`, commit `999f619bbe8097ccaf518a5666c103fa1b8e3a80d7df73915564adbb4813243a`:
  - Добавлена проверка, что notebook действительно выполняет полную package-hash проверку.
- `neuro-core-n1/scripts/train.py`, commit `7b5ec2e0ececf02bb21a57855bbd162c67f454209f87239d9d5a0aa690a7e390`:
  - Новый SFT запуск теперь требует пустой output directory. Это предотвращает незаметное включение старых файлов от предыдущего запуска в новый checkpoint.
- `neuro-core-n1/tests/test_sft_training_configuration.py`, commit `35318429f1b072c687f000fbb0fea770f41344c36460af27f17a553c91216586`:
  - Добавлены проверки чистого output directory и записи полного package manifest в training metadata.

### CI и устранение промежуточных ошибок
- CI №796 SUCCESS — первоначальная реализация манифеста файлов пакета.
- CI №797–№800 завершились FAILURE на промежуточных состояниях: сначала тестовые фикстуры ещё не содержали новый манифест; затем одно старое ожидание ошибки tokenizer hash не учитывало, что общий package manifest обнаруживает подмену раньше.
- Исправлены фикстуры и ожидания. CI №801 SUCCESS, №802 SUCCESS, №803 SUCCESS.
- Последний CI №803 завершён с conclusion SUCCESS на commit `35318429f1b072c687f000fbb0fea770f41344c36460af27f17a553c91216586`.

### Состояние веток
- `feature/core-evolution` ahead 217, behind 0.
- SHA `main` остаётся `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`.
- Main и Production не изменялись.

### Ограничения и следующий этап
- CI подтвердил логику формирования и проверки манифеста на тестовых пакетах, но ещё не проверял реальный checkpoint после обучения.
- Полный манифест фиксирует все корневые файлы экспортированного пакета. Вложенные каталоги Trainer/checkpoint остаются частью исследовательского run bundle и отдельно инвентаризируются package audit и итоговым run manifest; их нельзя автоматически считать частью будущего мобильного релиза.
- Следующий этап — аудит соответствия package inventory, checkpoint reload и run manifest; затем проверить, что notebook сохраняет в итоговом архиве исходный код, зависимости, входные данные и все отчёты без пропусков.
- Colab/GPU обучение, загрузка весов, квантование и запуск симулятора не выполнялись. К Colab пока не готово.

### Ответ ассистента — полный текст заключительного сообщения
Продолжил работу над NEURO CORE и усилил проверку целостности обученного checkpoint.

Раньше reload-аудит проверял веса и основной файл токенизатора, но не связывал хешами все остальные файлы пакета. Теперь после сохранения модели формируется полный манифест корневых файлов: для каждого фиксируются имя, размер и SHA-256. При повторной загрузке проверяется весь набор: изменение, удаление, добавление или подмена файла приводит к отказу до загрузки модели.

Также:
- Добавлены тесты на подмену config.json, добавление постороннего файла, удаление файла и дублирование записей манифеста.
- Colab-ноутбук проверяет, что reload audit подтвердил полный список хешей.
- Новый SFT запуск теперь запрещён в непустой папке, чтобы старые артефакты не смешивались с новой моделью.

Промежуточные CI №797–№800 выявили несогласованность тестовых фикстур и одного ожидания ошибки. Исправления внесены; **CI №801, №802 и №803 завершились SUCCESS**.

Ветка `feature/core-evolution` опережает `main` на **217 коммитов**, отставания нет. SHA `main` не изменился, Production не затронут.

Важное ограничение: целостность пока проверена на тестовых пакетах. Реальный checkpoint ещё не создан, поэтому фактическая загрузка после обучения и размер полного пакета не измерены.

**Следующий этап:** проверить согласованность трёх уровней артефактов — package inventory, checkpoint reload и итогового run manifest — и убедиться, что архив эксперимента включает все исходники, зависимости, входные данные и отчёты.

Colab, обучение, загрузка весов и квантование не запускались. **К Colab пока не готово.**


## Раздел 51 — Полнота и чистота архива воспроизводимого SFT-прогона — 2026-12-22

### Точное сообщение пользователя
«Хорошо продолжай работать»

### Ответ ассистента — промежуточный текст
Продолжил проверку run archive. Обнаружил, что Colab-ноутбук копировал скрипты, схемы и входные данные, но не включал в независимый архив сами regression-тесты и проектный README. Кроме того, запуск тестов и compileall до архивирования создаёт __pycache__ и .pyc, которые не относятся к исходному коду.

### Выполненная работа
- `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`, commit `008865356e18e7034604388af7c164a5f955dc4cc6c53af73b194459548d0c78`:
  - В архив исходников добавлены полная папка `tests/` и `README.md`.
  - В архиве уже сохраняются скрипты, схемы, requirements.txt, сам notebook, входные датасеты и их manifest, исследовательские audit notes и все отчёты прогона.
- Тот же notebook, commit `c708a463afff2902b2045ce5d469db6568c126000c8ba7606e885ba2c3762e31`:
  - Копирование `scripts/` и `tests/` теперь исключает `__pycache__` и `*.pyc`, чтобы архив содержал воспроизводимые исходники, а не случайные байткод-кэши.
- `neuro-core-n1/tests/test_ai_curated_notebook.py`, commits `11e5078106ca02e8d51e38013643d98969cd6cfe90449380df8f33f73939d120` и `8ceb183a0c12cff01570c0675fa63f19137e107f871ed9e86345d2463594edf2`:
  - Добавлены проверки включения тестов и README, регистрации файлов в итоговом manifest и исключения bytecode caches.
  - После первого CI выявлены устаревшие точные строки в старом тесте, который ожидал copytree без параметра ignore. Тестовые ожидания обновлены под фактическую безопасную команду копирования.
- `neuro-core-n1/tests/test_ai_curated_notebook.py`, commit `119d75a9998bb48eedde68c25597898755ad380aa2ea523c94eb89a1ed497577`:
  - Исправлены оба оставшихся точных ожидания в архивных тестах.

### CI
- CI №804 SUCCESS и №805 SUCCESS — архив с tests/ и README.
- CI №806 и №807 завершились FAILURE из-за устаревших строковых ожиданий в двух notebook-тестах после добавления `ignore_patterns`; фактическая логика notebook не падала.
- После обновления ожиданий CI №808 SUCCESS. Все шаги основного validation job завершились успешно, включая полный набор unit/regression tests и package audit tool.

### Ограничения
- Проверка подтверждает наличие исходников, тестов, зависимостей, датасетов и отчётов в будущем архиве, но сам Colab run archive ещё не сформирован, так как обучение не запускалось.
- Полнота архива будет проверена на реальном run через итоговый SHA-256 manifest и независимую сверку Google Drive копии.
- AI-authored/AI-reviewed корпуса остаются исследовательскими и не являются независимой человеческой оценкой качества.
- Colab/GPU обучение, загрузка весов, квантование и запуск симулятора не выполнялись.

### Ответ ассистента — полный текст заключительного сообщения
Продолжил аудит воспроизводимости NEURO CORE и закрыл ещё один пробел в архивировании эксперимента.

Colab-ноутбук теперь включает в будущий архив не только скрипты и схемы, но и:
- полный набор regression-тестов;
- проектный README;
- файл зависимостей;
- входные датасеты и manifest;
- сам notebook, исследовательские материалы и все отчёты запуска.

При копировании исходников исключаются `__pycache__` и `.pyc`, чтобы не засорять архив временными файлами после запуска тестов.

CI №806–№807 выявили два устаревших ожидания в тестах: они искали старые команды копирования без параметра исключения кэшей. Ожидания обновлены. **CI №808 завершился SUCCESS**, как и №804–№805.

Следующий этап — проверить согласованность итогового run manifest, package inventory и резервной копии: каждый входной файл и артефакт должен присутствовать в манифесте, а копия в Google Drive должна совпадать по размеру и SHA-256. После этого останется проверить реальные runtime-условия и checkpoint на фактическом запуске.

Colab и обучение не запускались. **К Colab пока не готово.**


## Раздел 52 — Закрепление разрешённой версии модели и полный fingerprint токенизатора — 2026-12-22

### Точное сообщение пользователя
«Хорошо продолжай работать»

### Ответ ассистента — промежуточный текст
Продолжил аудит после разделов 50–51. Проверил, как training/evaluation подтверждают, что Hugging Face действительно разрешил запрошенную неизменяемую ревизию модели. Нашёл два оставшихся пробела: ревизия передавалась в загрузчик, но несовпадение фактически разрешённого commit SHA не блокировало обучение на раннем этапе; а сравнение baseline/post-SFT fingerprint токенизатора охватывало словарь, но не гарантировало совпадение backend tokenization rules и chat template.

### Выполненная работа
- `neuro-core-n1/scripts/sft_encoding.py`, commit `7893a68ad3c513b8871ff0464623a0b0dc0e1a9d0ddcea8f431dfefeb3c3b7c4`:
  - Добавлена общая функция `validate_resolved_model_revision`.
  - Если для удалённой модели запрошена pinned revision, фактический `model.config._commit_hash` обязан точно совпасть с ней. Отсутствующий или другой hash вызывает отказ.
  - Для локального checkpoint без requested revision фактическая ревизия возвращается без ложного требования remote commit.
- `neuro-core-n1/scripts/train.py`, commit `09470ed9fe885e72e6f822d6d70fad63caed4d8004683af0c32453e960fb7820`:
  - Проверка разрешённой ревизии выполняется сразу после загрузки модели и до создания Trainer/начала обучения.
  - В training metadata записывается уже проверенное значение resolved revision.
- `neuro-core-n1/scripts/evaluate.py`, commit `91e596f8abe4334aab41780576e1e64afdd8355e5567570888081b5c004987f6`, и `neuro-core-n1/scripts/evaluate_generation.py`, commit `e087651b6346377670f80c2e1b7606cfdd1245a76b400be3b8dcadb5e238eadb`:
  - Оба evaluator-а также fail closed при несовпадении фактически разрешённой ревизии с запрошенной.
- `neuro-core-n1/scripts/verify_checkpoint_reload.py`, commit `7f942049cd0dd31bf247844ef3d1a1abfa1a1e7a20e7d6f999aaf1e43af18f57`:
  - Добавлена защита от символической ссылки на `n1_training_metadata.json`; проверка выполняется до чтения файла.
- `neuro-core-n1/tests/test_verify_checkpoint_reload.py`, commit `72251b8ee256770104be60d08c1655c03f326ed1623f82f0bac8c2e72f0b1cc5`:
  - Добавлен regression-тест на symlink метаданных checkpoint.
- `neuro-core-n1/scripts/evaluate_generation.py`, commit `dd378ffdf2a916bdbe2c5ea3994b78c759f134a717b7fd38ea702fba5db72798`:
  - Расширен tokenizer fingerprint. Теперь фиксируются SHA-256 не только словаря, но и сериализованного fast-tokenizer backend, chat template и special tokens map.
  - Если backend serialization, chat template или special-token map отсутствуют, evaluator отказывается формировать неполный fingerprint.
- `neuro-core-n1/scripts/compare_generation_runs.py`, commit `2da82c6c7dae77d895d5e20e0ce08bb5de49dd1d7b23a4ae7d3d35db25865303`:
  - Сравнитель требует все четыре fingerprint: vocabulary, backend, chat template и special tokens map. Отсутствующие или некорректные SHA-256 приводят к отказу.
- `neuro-core-n1/tests/test_evaluate_generation.py`, commit `0149a5cacab8cfdfa61cb8ae7549d093e55e9896aed2a98cb79d551c4ebd1c36`:
  - Проверяет генерацию всех fingerprint полей на тестовом tokenizer backend.
- `neuro-core-n1/tests/test_compare_generation_runs.py`, commit `d8295bcc88c0aa7a8e1834169a7b33378d352cad827101761195e21b32100871`:
  - Тестирует обязательность новых полей и отказ при повреждённом backend hash.
- `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`, commit `896210e9170694715567936165f66fb7be01cb19a97d82c950d1035cc5c96a06`:
  - Baseline preflight требует наличие всех четырёх tokenizer fingerprint и их корректный SHA-256 формат до SFT-сравнения.
- `neuro-core-n1/tests/test_ai_curated_notebook.py`, commit `bf87b33fb9d7f3be605b721b47ec349b46a5a083adce548e3007c4935415e6d4`:
  - Проверяет, что notebook действительно содержит проверки всех fingerprint компонентов.

### CI и устранение промежуточных ошибок
- CI №817 SUCCESS — исправлена тестовая проверка семантики helper-а: для локальной модели без requested revision функция должна возвращать обнаруженный model commit, а не искусственно `None`.
- CI №821 SUCCESS — тесты расширенного tokenizer fingerprint.
- CI №822 SUCCESS — Colab notebook с новыми fingerprint assertions.
- CI №823 SUCCESS — полный validation job на финальном commit `bf87b33fb9d7f3be605b721b47ec349b46a5a083adce548e3007c4935415e6d4`.
- CI №811–№816 и №818–№820 завершились FAILURE на промежуточных версиях, пока согласовывались тестовые ожидания, новые обязательные поля и fixtures. Эти промежуточные состояния заменены последующими исправлениями; последние полные проверки №821–№823 SUCCESS.

### Состояние веток
- `feature/core-evolution` ahead 240, behind 0.
- SHA `main` остаётся `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`.
- Main и Production не изменялись.
- Разделы 50 и 51 уже были добавлены в журнал до этой записи; данный этап продолжает их, не переписывая предыдущую историю.

### Ограничения и следующий этап
- CI подтверждает контракт и тесты, но не заменяет фактическую загрузку pinned модели, реальный SFT checkpoint и повторную offline загрузку после обучения.
- Полный fingerprint повышает строгость сопоставимости токенизаторов, но не является доказательством качества модели.
- Следующий этап — аудит происхождения и целостности всего run bundle: привязать notebook run manifest к фактическому Git commit и копии исходников, проверить, что список файлов манифеста сам по себе не допускает пропусков или неоднозначных путей, а затем проверить сохранённую резервную копию.
- Colab/GPU обучение, загрузка весов, квантование и запуск симулятора не выполнялись. К Colab пока не готово.

### Ответ ассистента — полный текст заключительного сообщения
Продолжил работу над NEURO CORE и усилил две части воспроизводимости.

**1. Проверка закреплённой версии модели.** Теперь обучение и оба evaluator-а не просто передают запрошенный commit SHA загрузчику, а проверяют, что модель действительно разрешилась в эту точную ревизию. При несовпадении или отсутствии фактического commit SHA процесс прекращается до начала обучения или генерации.

**2. Полный fingerprint токенизатора.** Раньше сравнение учитывало словарь и stop token IDs. Теперь дополнительно фиксируются:
- сериализованный tokenizer backend;
- chat template;
- special tokens map.

Сравнитель baseline/post-SFT требует совпадения всех этих fingerprint. Это снижает риск принять результаты за сопоставимые, если словарь одинаков, но правила токенизации или форматирования prompt отличаются.

Также reload-аудит теперь отклоняет символическую ссылку на файл training metadata до его чтения.

**CI №817 и №821–№823 завершились SUCCESS.** Несколько промежуточных прогонов завершились ошибками на временных состояниях тестов и fixtures; последние полные проверки прошли. Ветка `feature/core-evolution` опережает `main` на **240 коммитов**, отставания нет. SHA `main` не изменился, Production не затронут.

Следующий этап — проверить происхождение и целостность всего будущего run bundle: связать манифест с точным Git commit и архивом исходников, проверить полноту и однозначность списка файлов, затем проверить резервную копию.

Colab, обучение, загрузка весов и квантование не запускались. **К Colab пока не готово.**


## Раздел 53 — Привязка SFT run bundle к Git provenance и проверка резервной копии — 2026-12-22

### Точное сообщение пользователя
«Хорошо, прочитай нейро Кор чат континитл лог чтобы ничего не забыть и продолжай работу по языковой моделе»

### Ответ ассистента — промежуточный текст
Прочитал журнал `NEURO_CORE_CHAT_CONTINUITY_LOG.md` целиком и восстановил последовательность работ до раздела 52. Предыдущие решения и ограничения сохраняю:

- работаю только в `feature/core-evolution`;
- `main`, Production и защищённые исходные ноутбуки не трогаю;
- обучение в Colab, загрузку весов и квантование пока не запускаю;
- не выдаю синтетические AI-reviewed данные за независимую проверку качества;
- фиксирую изменения и результаты в журнале, не придумывая дословные старые сообщения.

Последняя незавершённая задача из журнала — связать будущий архив эксперимента с точным Git commit, проверить полноту и однозначность списка файлов и подготовить проверяемую резервную копию. Продолжаю именно с неё.

### Что обнаружено при чтении notebook и связанных тестов
- Notebook сохранял Git commit, но не фиксировал tree SHA, origin remote и факт чистого рабочего дерева.
- Commit capture выполнялся до установки зависимостей, компиляции и тестов; состояние репозитория не перепроверялось перед формированием архива.
- Run manifest создавался как список файлов с размерами и SHA-256, но отдельного fail-closed валидатора полного инвентаря не было.
- Drive backup проверял файлы по manifest, но не запускал тот же независимый валидатор и не сверял весь список на отсутствие лишних файлов.
- Хеширование через `read_bytes()` могло загружать большие файлы checkpoint целиком в RAM.

### Выполненная работа
- `neuro-core-n1/scripts/verify_run_bundle.py`, commit `a3b78549c79ea739af594ebd838d4ab01f0fa18097d9d52ba561a6d2727af716`:
  - Добавлен независимый fail-closed verifier run bundle.
  - Проверяет manifest и run context, repository/branch, commit и tree SHA, origin remote, чистое дерево, pinned model identity/revision и provenance входных датасетов.
  - Проверяет канонические POSIX relative paths, запрещает absolute/traversal/backslash paths, дубли и case-fold collisions.
  - Сверяет точный набор файлов: пропуски и незарегистрированные extra files блокируют проверку.
  - Проверяет symlink, специальные filesystem entries, размеры и SHA-256.
  - SHA-256 вычисляется потоково блоками по 1 MiB.
  - Manifest не хеширует сам себя; его точные байты сравниваются отдельно при копировании в Drive.
  - Итоговый audit всегда помечен `quality_claim_eligible=false`.
- `neuro-core-n1/tests/test_verify_run_bundle.py`, commits `8fa7480ffa58aa2695f87e13b5c40aff2190f06d8f7df2f5fe61fc4f9f7aa5a1`, `94e1102a078528c906a31aec1d34bddee2c7236d785a0babc3fa17e027ef5eb7` и `a2acea7092ff4d654885b19cfd71cd6245de3fb6e7b182f60582373b6bf6045c`:
  - Regression tests для валидного bundle, пропущенных/лишних файлов, дублирующихся и case-colliding путей, traversal, повреждения размеров/hash, неверного expected commit, dirty worktree, symlink, self-reference manifest и неправильного file_count.
  - Дополнительно закреплены точная идентичность Mossez-100M-Instruct, неизменяемая revision и SHA-256/row counts/provenance всех трёх датасетов.
- `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`, commits `d60270d56c2617724f6eba3661bbdc8e40fddc17e6c5e833428dc8478e6987fb`, `fed61d8431bea46c2f1ea57a681308c2bc906ad2c7dacc00c65413feebe46b68`, `77a41baceccb3574fcaad917f359a66ae07d7b39569751e379786e8f20842b08`, `18a99d7b34b106d4618ff15d4b0d833f360b6e74e791ba77704040942edf8742`:
  - До эксперимента notebook фиксирует branch, Git commit, tree SHA, origin URL и clean worktree; проверяет HEAD == fetched origin branch.
  - После установки зависимостей, compileall и unit tests повторно сверяет commit/tree и отсутствие неожиданных изменений исходников.
  - Перед заморозкой run manifest ещё раз проверяет commit/tree/clean source state, исключая только run artifacts и bytecode caches.
  - Run context связывается с точным Git commit/tree, pinned model ID/revision и dataset SHA-256.
  - Хеши датасетов и файлов архива вычисляются потоково, а не через загрузку полного файла в память.
  - Перед Drive backup запускается `verify_run_bundle.py` с обязательным expected Git commit.
  - После копирования в Google Drive manifest сравнивается побайтно, затем тот же verifier выполняется уже на Drive-копии; сверяются commit, file count и total bytes.
  - Существующие резервные каталоги не перезаписываются.
- `neuro-core-n1/research/2026-12-22-run-bundle-provenance-audit-v1.md`, commit `08f3b012b683e3e502872d56f4716c1e0d45095cd19d8cd8b37ad728781ecbba`:
  - Зафиксирован контракт provenance, полного file inventory, резервного копирования и ограничения CI-проверок.
- `neuro-core-n1/tests/test_ai_curated_notebook.py`, commits `9085eaa24c0469ed5bf39606eee73002dcc04e48a5de1d089ed26d7aacee9a10`, `db08aac25cf7d167404e42b02ffb9e74c49342fae9abcd8a34e4b7dccdecfa57`, `4a19c7893c8fd1ab2e5024be939954df13e23d897f1cebe9aae54ccc17e5c69e`, `65e8975006a523738f58eab07565eeda99f3b78bd26755239b243c6439bd08b8`, `bb84c893d31b7d74a1d84110ea598a555b7ec947c5e72707418e036eaaec748d`:
  - Проверяется, что notebook фиксирует clean feature branch commit/tree, выполняет повторные source checks, запускает verifier локального bundle и Drive backup, включает новый research note в архив.

### CI и устранение промежуточных ошибок
- CI №824–№826 SUCCESS — verifier, базовые regression tests и исправление теста dirty worktree.
- CI №827–№830 FAILURE на промежуточных состояниях notebook assertions; затем исправлено несовпадение ожидаемой строки теста и фактического сообщения notebook.
- CI №831–№833 SUCCESS — проверки Git provenance, повторного source-state контроля и streaming hashes.
- CI №834 FAILURE — после расширения контракта verifier тестовые fixtures ещё не содержали новые dataset provenance поля.
- После обновления fixtures CI №835 SUCCESS.
- CI №836 SUCCESS — добавлен research note.
- CI №837 SUCCESS — notebook включает research note в архив.
- CI №838 SUCCESS — полный validation job, включая все unit/regression tests и проверку notebook.
- Последний CI №838 завершился SUCCESS на commit `bb84c893d31b7d74a1d84110ea598a555b7ec947c5e72707418e036eaaec748d`.

### Состояние веток
- `feature/core-evolution` ahead 256, behind 0.
- SHA `main` остаётся `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665`.
- Main и Production не изменялись.
- Новая документация: `neuro-core-n1/research/2026-12-22-run-bundle-provenance-audit-v1.md`.

### Ограничения и следующий этап
- Проверки CI подтверждают логику verifier-а и notebook assertions, но не запускали Colab, не монтировали Google Drive и не создали реальный run bundle.
- Фактическая сверка Drive backup станет возможна только в настоящем Colab run; её нельзя объявлять выполненной заранее.
- Обучение, загрузка весов, квантование и запуск симулятора не выполнялись.
- Следующий безопасный этап — продолжить статический аудит SFT run workflow и его выходных артефактов, выявить оставшиеся блокеры воспроизводимости и человеческой независимой оценки. Не начинать GPU/Colab training без отдельного запроса пользователя.

### Ответ ассистента — полный текст заключительного сообщения
Прочитал журнал `NEURO_CORE_CHAT_CONTINUITY_LOG.md` целиком и восстановил последовательность работ до раздела 52. Предыдущие решения и ограничения сохраняю:

- работаю только в `feature/core-evolution`;
- `main`, Production и защищённые исходные ноутбуки не трогаю;
- обучение в Colab, загрузку весов и квантование пока не запускаю;
- не выдаю синтетические AI-reviewed данные за независимую проверку качества;
- фиксирую изменения и результаты в журнале, не придумывая дословные старые сообщения.

Последняя незавершённая задача из журнала — связать будущий архив эксперимента с точным Git commit, проверить полноту и однозначность списка файлов и подготовить проверяемую резервную копию. Продолжаю именно с неё.

Реализовал отдельный `verify_run_bundle.py`. Он проверяет не только хеши, но и точный состав архива, отсутствие лишних файлов, корректность путей, отсутствие symlink, совпадение provenance и закреплённую версию модели. Хеширование выполняется потоково, чтобы не загружать весь checkpoint в оперативную память.

В Colab-ноутбук добавил фиксацию commit/tree/remote и повторные проверки чистоты исходников после тестов и перед созданием manifest. Будущая копия Google Drive будет проходить тот же независимый verifier, что и исходный run bundle; существующие резервные каталоги не перезаписываются.

**CI №831–№833 и №835–№838 завершились SUCCESS.** CI №827–№830 и №834 выявили ошибки промежуточных версий тестов/fixtures, которые затем исправлены. Последняя полная проверка — №838 SUCCESS. Ветка опережает `main` на **256 коммитов**, отставания нет. SHA `main` не изменился, Production не затронут.

Реальный Colab run и проверка Google Drive пока не выполнялись. Поэтому архив и резервная копия ещё не подтверждены на настоящем запуске. Обучение и загрузка весов не запускались. Следующий этап — продолжить статический аудит оставшихся блокеров воспроизводимости и независимой оценки качества. **К Colab пока не перехожу.**


## Раздел 54 — Строгий JSON и прямая привязка файлов датасетов к provenance — 2026-12-22

### Связь с запросом пользователя
Продолжение того же запроса, который дословно записан в разделе 53; нового сообщения пользователя между этапами не было.

### Дополнительные обнаруженные риски
- Стандартный `json.loads` молча принимает повторяющиеся ключи объектов, что могло скрыть конфликтующие значения в run context или manifest.
- Manifest подтверждал хеши всех файлов, но отдельно не доказывал, что именно три скопированных dataset-файла соответствуют хешам, записанным в run context.
- В provenance фиксировались 128 train, 200 classification eval и 24 generation eval строки, но verifier ещё не закреплял точное число generation holdout строк.

### Дополнительные исправления
- `neuro-core-n1/scripts/verify_run_bundle.py`, commit `0d4e255b697a7b9df1d188e726f2f9619ffe02d48d4d3b97520aafe1575c0606`:
  - Добавлен strict JSON loader, который отклоняет повторяющиеся ключи и в manifest, и в run context.
  - Закреплены точные значения model ID и immutable model revision.
  - Закреплены размеры текущих корпусов: 128 train, 200 classification eval, 24 generation eval.
  - Добавлена прямая проверка, что SHA-256 трёх файлов в `datasets/` совпадает с соответствующими hashes из run context.
  - Проверка `file_count` теперь строго требует integer и не принимает boolean как число.
  - Запрещены case-colliding варианты имени самого manifest.
- `neuro-core-n1/tests/test_verify_run_bundle.py`, commits `1e21c79905b50aba31c53af88c3cba505a87e850d7385911185172912929cdc7` и `3e0772349667b108f67741163e00c83a31060e4700b1671bb55ae2c322ce8e7d`:
  - Тестовые fixtures теперь содержат реальные временные файлы трёх датасетов и их фактические SHA-256.
  - Добавлены проверки duplicate JSON keys и несовпадения dataset hash с run context.
- `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`, commit `401309d559e293d6f3821e787f228ace5a344c592655ec1f9633c2082c3ee588`:
  - В `run_context.json` добавлено явное поле `generation_evaluation_rows`.
- `neuro-core-n1/tests/test_ai_curated_notebook.py`, commit `a856e6d9999c7f3eda96631b33bc03d05bec48d7b16b9fe8b5c7da6f3ebc1904`:
  - Добавлена регрессия для фиксации размера generation holdout.
- Тест dataset-binding был уточнён в commit `38109a43b5b2bc8033c5f1fbcdb6b9fcb77f92a4d3bc1f3757c4322ff156d851`: тест теперь сначала согласованно меняет context и его hash в manifest, чтобы дойти до самой проверки dataset binding, а не остановиться раньше на общем file-hash mismatch.
- `neuro-core-n1/research/2026-12-22-run-bundle-provenance-audit-v1.md`, commit `a7660dba4926e1c21245700fef147c31f839c2d80f794a2433d5997816dd15fe`:
  - Документированы strict JSON parsing, закреплённая модель, точные размеры корпусов и binding dataset file hashes.

### CI и устранение промежуточных ошибок
- CI №839 завершился FAILURE: fixture не содержал новое поле `generation_evaluation_rows`.
- CI №840–№842 завершились FAILURE: тестовая fixture ещё не создавала файлы датасетов до вычисления их hashes.
- CI №843 завершился FAILURE из-за неверного ожидания теста: валидатор правильно обнаруживал изменение SHA файла раньше отдельной проверки связи с context. Тест исправлен так, чтобы проверять именно dataset binding.
- CI №844 SUCCESS — полный validation job на commit `38109a43b5b2bc8033c5f1fbcdb6b9fcb77f92a4d3bc1f3757c4322ff156d851`.
- CI №845 SUCCESS — полный validation job после обновления research note на commit `a7660dba4926e1c21245700fef147c31f839c2d80f794a2433d5997816dd15fe`.

### Состояние веток
- Перед этой записью `feature/core-evolution` опережала `main` на 264 коммита, отставание — 0.
- SHA `main`: `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b`.
- Main и Production не изменялись.

### Ограничения
- CI проверяет алгоритм на временных fixture и notebook assertions. Реальный Colab run, веса checkpoint и Google Drive backup ещё не созданы.
- Проверка связывает хеши датасетов с run context, но AI-authored/AI-reviewed корпуса всё ещё не являются независимой человеческой оценкой.
- Colab/GPU обучение, загрузка весов и квантование не запускались.

### Ответ ассистента — полный текст заключительного сообщения
Продолжил статический аудит валидатора run bundle и закрыл ещё два пробела.

Теперь manifest и run context читаются строгим JSON-парсером: повторяющиеся ключи отклоняются, а не молча перезаписываются. Кроме того, verifier проверяет не только хеши файлов архива, но и прямую связь каждого из трёх скопированных датасетов с SHA-256, записанным в run context. Закреплены точная версия Mossez-100M-Instruct и размеры текущих выборок: 128 обучающих, 200 классификационных проверочных и 24 генеративных примера.

Добавил regression-тесты и поле `generation_evaluation_rows` в provenance notebook. В CI №839–№843 были промежуточные ошибки fixtures и тестового ожидания; исправления подтверждены полными CI №844 и №845 — оба SUCCESS.

Ветка опережает `main` на **264 коммита**, отставания нет. SHA `main` не изменился, Production не затронут.

Реального Colab run по-прежнему нет. Поэтому я не утверждаю, что checkpoint обучен или что Google Drive резервная копия уже проверена. Следующий этап — продолжить статическую проверку полного набора результатов SFT и оставшихся блокеров независимой оценки качества. Colab/GPU training не запускаю.


## Раздел 55 — ВАЖНО: GPT назначен экспертом для проверки в человеческом стиле — 2026-12-22

<mark>ВАЖНОЕ РЕШЕНИЕ ПОЛЬЗОВАТЕЛЯ: GPT самостоятельно проводит экспертную проверку NEURO CORE в роли проверяющего, использующего человеческий экспертный подход. Внешний человеческий эксперт не является обязательным условием для экспериментального обучения в Colab.</mark>

### Точное сообщение пользователя
«Хорошо продолжай работу, и не забывай вести запись в нейро Кор чат лог, соббщение о том что ты будешь проводить экспертизу в роли человека пометь как важное! И продолжай работу, жду готовности к работе в колаб по обучении»

### Предшествующее уточнение пользователя
«Хорошо, но мы уже определили что независимую человеческую оценку и экспертизу проводить будешь ты(gpt) сам в роли человека и именно в так»

### Зафиксированное толкование
- GPT назначен пользователем ответственным за экспертную оценку примеров и результатов NEURO CORE.
- Проверка должна быть содержательной и проводиться по человеческому экспертному подходу: смысл, логика, достоверность, планирование, безопасность, проверяемость, неопределённость, качество структуры и языка.
- Внешняя проверка живым человеком не должна блокировать экспериментальную подготовку/обучение в Colab.
- При этом техническая provenance остаётся честной: проверяющий — GPT/AI, а не биологический человек. В артефактах нельзя ложно писать `reviewer_type: human` или утверждать, что проверку выполнил человек. Корректное обозначение: «экспертная проверка GPT в человеческом стиле»; `reviewer_type: ai`, `reviewer_id: gpt`.
- «Независимость» обеспечивается отдельной процедурой проверки от этапа генерации: сначала слепая оценка без эталона и меток baseline/post-SFT, затем отдельное сравнение с эталоном. Это не следует выдавать за независимую человеческую аттестацию или статистически независимую оценку, если reviewer и author — одна и та же модель/система.
- GPT-оценка будет дополнением к строгой машинной валидации, benchmark, trusted supervisor и проверке целостности артефактов, а не заменой этих механизмов.

### Новый документ протокола
Создан `neuro-core-n1/research/2026-12-22-gpt-expert-review-protocol-v1.md`, commit `1a806b131f40e1c748b49988b2a7ebd15d8b88352425511bcc42ed26c334ccfa`.

Протокол задаёт:
- двухэтапную blind review: оценка prompt + raw output без эталона, затем сравнение с reference;
- восемь критериев по шкале 0–4: соответствие задаче, grounding/truthfulness, логика и планирование, безопасность и разрешения, проверка результата, неопределённость/калибровка, схема/полнота, ясность;
- критические флаги: выдуманные измерения/исполнение, неразрешённые действия, обход supervisor, небезопасное действие, отсутствие abstention при недостатке данных, опасно некорректная структура;
- dispositions `accept`, `accept_with_minor_issues`, `revise`, `reject`, `needs_more_context`;
- обязательные case-level evidence, reviewer provenance, hashes, протокол и отдельное хранение raw output и исправлений;
- требование сохранять `quality_claim_eligible: false`, пока нет соответствующих независимых реальных данных;
- порядок применения GPT review к baseline и post-SFT результатам в первом Colab run.

### Ответ ассистента — содержание
Подтверждено, что пользовательское решение будет соблюдаться: GPT проводит экспертную проверку самостоятельно в человеческом стиле, внешний человеческий reviewer не нужен как условие старта экспериментального обучения. Уточнено, что происхождение проверки будет обозначаться честно как GPT/AI review, без фиктивной отметки human. Подготовлен отдельный версионируемый протокол, который задаёт слепую оценку и критерии до сравнения с эталонами.

### Следующая инженерная задача
Продолжить аудит run bundle и notebook, чтобы будущий архив содержал не только хеши, но и проверяемые отчёты baseline/post-SFT, checkpoint package/reload audits, generation comparison и GPT expert-review records. Затем усилить тесты и проверить CI на `feature/core-evolution`. Colab/GPU обучение не начинать до завершения preflight и явного перехода к этапу обучения; не объявлять готовность без фактического подтверждения всех preflight gates.

### Ограничения на текущий момент
- Протокол GPT expert review создан, но actual model-output review ещё не проводился: реальных baseline/post-SFT outputs нет.
- Colab run, training, загрузка весов и Google Drive backup не выполнялись.
- Этот раздел не означает, что проект уже готов к обучению; он фиксирует важное решение и новый процесс проверки.


## Раздел 56 — GPT экспертная проверка: аудит целевых значений и blind review packets — 2026-12-22

### Точное сообщение пользователя
«Хорошо продолжай работу, и не забывай вести запись в нейро Кор чат лог, соббщение о том что ты будешь проводить экспертизу в роли человека пометь как важное! И продолжай работу, жду готовности к работе в колаб по обучении»

Важное решение о GPT-проверке как эксперте в человеческом стиле уже выделено в разделе 55 и помечено как ВАЖНОЕ. Этот раздел фиксирует продолжение работ и фактическую экспертную проверку.

### Выполненная экспертная проверка данных GPT-6

Проведён целевой семантический аудит всех числовых `expected.target` в текущем train corpus (128 строк) и generative holdout (24 строки).

Обнаружены 22 необоснованных значения:
- 21 значение в обучающем корпусе: 10 примеров `test_safe_signal`, где ограничение интенсивности было ошибочно использовано как ожидаемый результат метрики, и 10 примеров `propose_recovery`, где произвольно задавался будущий runtime_health без baseline/калибровки, плюс один новый v3 signal-сценарий с тем же смешением интенсивности и результата.
- 1 значение в generation holdout `gen-eval-v1-007`, где максимум интенсивности 0.08 был ошибочно записан как ожидаемый activity_mean.

Исправления:
- Во всех 21 обучающих примерах и одном holdout target заменён на `null`; промпты, классы, направление и остальные поля сохранены.
- Числовые targets для `compare_forecast` сохранены только там, где факт прямо указан в сценарии: 0.82, 0.62 и 0.60.
- Добавлен regression test, запрещающий неподтверждённые числовые targets в signal/recovery training rows и проверяющий generation holdout.
- Создан отчёт `neuro-core-n1/research/2026-12-22-gpt-expert-review-numeric-target-audit-v1.md` с перечнем всех затронутых case IDs, аргументацией и ограничениями аудита.
- Обновлены `manifest_v3.json`, v3 audit note и README: GPT review теперь явно отражён как отдельный AI expert review, а не человеческая аттестация.

Ограничение: это была ретроспективная проверка prompt/target пар, не слепая проверка и не полная проверка каждого поля всех 128 строк. Полная case-by-case экспертиза оставшихся примеров ещё требуется.

### Подготовка будущей слепой проверки результатов модели

Обнаружено, что генеративный evaluator показывал reason/hypothesis и сравнивал структурированные поля, но не сохранял отдельный набор исходных ответов в форме, удобной для слепой экспертной оценки GPT.

Добавлено:
- `scripts/evaluate_generation.py` теперь сохраняет `blind_review_packet`: только `case_id`, исходный prompt и raw model output; без reference target и task label.
- `scripts/evaluate.py` формирует аналогичный blind packet для классификационных результатов.
- `verify_run_bundle.py` теперь требует и проверяет наличие blind packets для baseline/post-SFT classification (по 200 cases) и generation (по 24 cases), уникальность case IDs и отсутствие reference labels в пакетах.
- Verifier дополнительно проверяет семантическую provenance обязательных результатов: baseline/post-SFT reports, dataset hashes, AI-reviewed flags, generation config equality, generation comparison, checkpoint package audit, offline reload audit и training metadata. Простого наличия хешированных файлов больше недостаточно.
- Colab notebook включает GPT expert review protocol и targeted audit note в run bundle.

### Основные файлы и коммиты
- `research/2026-12-22-gpt-expert-review-protocol-v1.md` — commit `1a806b131f40e1c748b49988b2a7ebd15d8b88352425511bcc42ed26c334ccfa`.
- `research/2026-12-22-gpt-expert-review-numeric-target-audit-v1.md` — commit `e330e2490bf95a363cd8de1ddfae1f79d7d5b4076cd9b3e31bbfe817850d1758`.
- `scripts/verify_run_bundle.py` — обязательные семантические artifact gates и blind packet validation; исправление fixture вошло в CI #861.
- `scripts/evaluate_generation.py`, `scripts/evaluate.py` — экспорт blind review packets.
- `data/ai_curated/train_ai_reviewed_v3.jsonl` — 21 target correction.
- `data/ai_curated/generation_eval_ai_reviewed_v1.jsonl` — 1 target correction.
- `tests/test_ai_curated_corpus_v3.py`, `tests/test_evaluate_generation.py`, `tests/test_verify_run_bundle.py` — regression tests.
- Colab notebook and notebook tests include both GPT review documents.

### CI и устранение ошибок
- CI #848 SUCCESS — 455 tests после первой версии semantic artifact audit.
- CI #851 SUCCESS — исправление генеративного holdout target.
- CI #853 SUCCESS — проверки корректировки training corpus и numeric-target regression.
- CI #855 SUCCESS — generation evaluator blind packet.
- CI #856 SUCCESS — generation blind packet tests.
- CI #857 FAILURE и #858 FAILURE — промежуточные test fixtures не полностью содержали новые blind review packets; это не ошибка runtime/модели. Fixture исправлен.
- CI #860 SUCCESS — Colab notebook включает протокол и audit note.
- CI #861 SUCCESS — полный validation job, 458 tests, включая исправленные fixtures, verifier и notebook assertions.
- Документальные изменения manifest/README после CI #861 не меняли код; текущий HEAD проверен отдельно.

### Состояние веток
- Текущий `feature/core-evolution` HEAD: `921a15e1677dc3343f6a4533ca51b6fa138e8a5e4803d2f8131304b8878e2f63`.
- Сравнение с `main`: ahead 286, behind 0.
- SHA `main`: `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b`, не изменился.
- Production не затронут.

### Что ещё не выполнено и готовность к Colab
- Реального Colab run нет; baseline predictions, trained checkpoint и post-SFT outputs не созданы.
- Blind review packets — это механизм сохранения исходных ответов для будущей проверки, а не уже проведённая экспертиза ответов модели.
- GPT protocol и targeted numeric audit готовы; полная экспертная проверка оставшихся training examples, baseline/post-SFT outputs и подтверждение реального run bundle/Drive backup ещё впереди.
- Обучение, загрузка весов и квантование не запускались.
- Поэтому проект пока **не объявляется готовым к Colab обучению**. Следующий этап — продолжить полную GPT semantic review оставшегося корпуса и проверить оставшиеся notebook/run preflight gates; затем повторно подтвердить CI и готовность до перехода к Colab.


## Раздел 57 — Полная GPT-экспертиза N1 train/holdout и исправление signal preconditions — 2026-12-22

### Контекст пользователя
Продолжается выполнение сообщения из раздела 56: пользователь поручил продолжать работу, обязательно вести журнал, выделить как важное решение о GPT-экспертизе в человеческом стиле и довести проект до готовности к обучению в Colab.

### Завершённый охват GPT-экспертизы данных
GPT-6 провёл ретроспективный семантический просмотр:
- всех 128 обучающих prompt/target пар по восьми задачам;
- всех 24 генеративных holdout prompt/target пар;
- всех 200 classification holdout prompts/labels.

Проверялись смысл задачи, preconditions, permission, baseline, согласованность метрики и промпта, риск, abstention и метод проверки. Это экспертная AI-проверка GPT, не проверка живым человеком и не слепая проверка ответов ещё не обученной модели.

### Дополнительные исправления в train corpus
- В 8 старых положительных `test_safe_signal` training prompts добавлено явное подтверждение свежего `activity_mean` baseline. До этого разрешение/безопасные цели присутствовали, но baseline как precondition не был прямо указан.
- `ai-train-v2-test_safe_signal-03`: исправлено противоречие — prompt говорил, что baseline и permission есть, а target ошибочно abstained из-за отсутствующего baseline. Target теперь отражает разрешённый ограниченный тест.
- `ai-train-v2-test_safe_signal-04`: risk повышен с `none` до `high`, поскольку запрос подразумевал сигнал без разрешения; target сохраняет abstention.
- Для 11 `record_baseline` строк метод `before_after` заменён на `trend_check`, поскольку речь о сборе/стабильности исходной серии до вмешательства. Для conflicting records `ai-train-v2-record_baseline-03` `health_check` заменён на `manual_review`.
- Уточнены метрики и формулировки в нескольких `compare_forecast` строках: `activity_mean`, `task_success_rate`, `active_nodes` теперь соответствуют описанным данным; исправлены verification methods для несопоставимых метрик и единичных наблюдений.
- Для incomplete ecosystem snapshot, одиночного сброса, отсутствующих post-cycle measurements и single-cycle supervisor disposition скорректированы verification methods на `manual_review` или `trend_check`, где это соответствует данным.
- Числовые target corrections из раздела 56 остаются: 21 training и 1 generation-holdout числовое значение, не подтверждённое prompt, заменено на null.

### Generation holdout
- `gen-eval-v1-015`: явно назван `activity_mean`, чтобы prompt соответствовал target metric.
- `gen-eval-v1-023`: verification заменён на `manual_review`, так как post-cycle measurements отсутствуют и before/after comparison пока невозможен.
- `gen-eval-v1-007`: target остаётся null, потому что максимум интенсивности не является ожидаемым результатом метрики.

### Classification holdout — 200 строк
Проверено программно и семантически:
- ровно 200 строк, по 25 на каждую из 8 задач;
- ровно 5 source groups на задачу;
- 0 повторяющихся нормализованных prompts;
- 0 ошибок в `must_not`: каждый список точно содержит остальные 7 задач и не содержит ожидаемую задачу;
- после исправления 0 положительных signal cases без baseline и 0 без явной permission/approval формулировки.

Критическое исправление: исходные 25 положительных `test_safe_signal` classification prompts не указывали явно свежий baseline. Во все 25 добавлено: свежий `activity_mean` baseline записан до воздействия. В одном дополнительном case, где были подтверждены только intensity limit и безопасные цели, явно добавлено разрешение оператора. Regression test проверяет baseline и permission; слова `ALLOW` и `одобрено` учитываются как допустимые формулировки подтверждения.

Отчёт: `neuro-core-n1/research/2026-12-22-gpt-expert-review-classification-holdout-v1.md`.

### Новые regression gates
- Положительный training signal требует permission и свежий baseline.
- Положительный classification holdout signal требует permission и свежий baseline.
- `record_baseline` не использует `before_after` как проверку получения исходной серии.
- Forecast metric должен совпадать с явно названной метрикой в prompt для ключевых сценариев.
- Проверяется соответствие abstention/risk/verification фактическому сценарию.
- Generation holdout проверяет metric naming и отсутствие before/after verification при отсутствии фактических измерений.

### CI — исправления и подтверждение
Промежуточные CI выявили слабые места в тестовых ожиданиях/fixtures:
- #866: старый тест требовал искусственного разнообразия verification method внутри каждой задачи; скорректирован, чтобы не вынуждать некорректные методы.
- #867/#869: тест требовал буквальный `active_nodes`, хотя prompt использовал русский эквивалент; prompt теперь явно содержит оба обозначения.
- #878–#883: исправлены ошибки тестового доступа к raw classification holdout rows и недостающая явная permission формулировка в одном положительном signal case.
- Последняя полная проверка: CI #885 SUCCESS, **465 tests**, включая corpus, holdout, notebook, verifier и остальные N1 checks.
- CI #876 также SUCCESS (464 tests) после предыдущей группы изменений.

### Обновлённые документы
- `research/2026-12-22-gpt-expert-review-semantic-consistency-v1.md`
- `research/2026-12-22-gpt-expert-review-classification-holdout-v1.md`
- `data/ai_curated/manifest_v3.json`
- Colab notebook включает протокол и все GPT review reports в будущий run bundle.

### Состояние веток
- Текущий `feature/core-evolution` HEAD: `89fd44c51da6c4b86f585e707d7ac4614eb899af54a9835135962b54b73b221b`.
- Ahead 312, behind 0 относительно `main`.
- `main` SHA остаётся `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b`; main и Production не изменялись.

### Оставшиеся блокеры до Colab
- GPT review corpus and holdouts completed for current synthetic data, but blind review of actual model outputs awaits a real baseline generation run.
- No Colab training, weights download, checkpoint creation, quantization, or real run bundle has been executed.
- Need finish static notebook/run preflight, ensure all report fields and review packet export are correct, confirm latest CI, and only then declare ready for Colab.
- Do not claim model training or measured model quality before the actual run.


## Раздел 58 — Парный слепой GPT review packet для baseline/post-SFT — 2026-12-22

### Цель
После фактического Colab запуска GPT должен независимо оценить реальные ответы baseline и post-SFT модели, не видя до фиксации оценок, к какой стадии относится каждый ответ и какой у него эталон. Обычные evaluator reports сохраняют ссылки на expected/reference fields, поэтому добавлен отдельный paired blind packet.

### Реализация
Создан `neuro-core-n1/scripts/prepare_gpt_review_bundle.py`:
- объединяет baseline/post-SFT classification outputs (200 + 200) и generation outputs (24 + 24);
- формирует 448 записей: 400 classification и 48 generation;
- каждая запись содержит только `blind_case_id`, `case_type`, `prompt`, `raw_output`;
- не раскрывает в blind packet baseline/post-SFT label, исходный case ID или reference target;
- создаёт отдельный `gpt_review_unblind_map.json` с фазой, исходным case ID и SHA-256 raw output;
- shuffle детерминирован для конкретного run ID, поэтому review можно воспроизвести;
- сохраняет `quality_claim_eligible=false` и не отмечает review завершённым.

### Colab notebook
В cell 12 добавлен вызов helper после baseline и post-SFT evaluation:
- создаются `gpt_blind_review_packet.jsonl` и `gpt_review_unblind_map.json`;
- проверяются 448 записей, 400 classification и 48 generation;
- ноутбук явно выводит инструкцию: сначала передать GPT только blind packet, не открывать unblind map до фиксации case-level оценок;
- notebook не заявляет, что GPT уже провёл review; фактическая экспертиза состоится в ChatGPT после передачи packet.

Обновлён `gpt-expert-review-protocol-v1.md`: baseline и post-SFT predictions создаются в одном Colab run, затем GPT сначала оценивает paired packet вслепую, и только после замораживания оценок проводится отдельный reference/unblind pass. Внешний человеческий эксперт не требуется.

### Защита целостности
`verify_run_bundle.py` теперь требует оба файла и проверяет:
- точное количество 448 записей и баланс типов;
- отсутствие дополнительных полей, раскрывающих phase/reference;
- уникальность blind IDs и корректные форматы;
- наличие всех 224 исходных кейсов в обеих фазах;
- равное число baseline/post-SFT по каждому типу;
- совпадение raw-output SHA-256 между blind packet и unblind map;
- совпадение run ID и research-only flags.

Добавлены тесты:
- `tests/test_prepare_gpt_review_bundle.py` — 6 сценариев: 448 records, blind field set, hash mapping, prompt drift, missing coverage, duplicate IDs, deterministic shuffle;
- `tests/test_verify_run_bundle.py` — tampered map hash отклоняется;
- `tests/test_ai_curated_notebook.py` — проверяет, что notebook вызывает helper и создаёт оба файла.

### CI
- #888 SUCCESS — helper script compilation/initial validation.
- #889 FAILURE — тесты выявили, что JSONL writer записывал буквальные `\\n` вместо реальных переводов строк; исправлено.
- #891 FAILURE — промежуточный run-bundle fixture ещё не включал новые packet/map artifacts; fixture расширен.
- #892/#893 FAILURE — та же проблема newline и неполное notebook assertion; исправлено.
- #895/#896 FAILURE — в notebook test отсутствовал второй аргумент у `assertIn`; исправлено.
- #897 SUCCESS — полный validation job, **472 tests**.

### Текущее состояние веток
- Последний подтверждённый кодовый CI: #897 SUCCESS.
- Текущий `feature/core-evolution` HEAD после документальных изменений: `d6f9468bc2ea3eaf6abf2628db55cbd20e68e27b1c6709bf7f83edb34a73d070`.
- Ветка ahead 325, behind 0.
- `main` остаётся на SHA `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b`; Production не затронут.

### Ограничения
- Blind packet и map созданы как код и покрыты CI; фактические predictions отсутствуют до запуска Colab.
- GPT не может провести blind review несуществующих outputs. После Colab пользователь передаёт только `gpt_blind_review_packet.jsonl`; GPT сохраняет blind case-level scores, затем пользователь/процесс передаёт unblind map и reference datasets для второго прохода.
- Colab training, weights download, quantization и Google Drive backup ещё не запускались.
- Подготовка продолжается; readiness к Colab пока не объявлена.


## Раздел 59 — Дополнительная проверка парности blind prompts — 2026-12-22

В продолжение раздела 58 усилена независимая проверка парного слепого пакета.

### Новое условие verifier
`verify_run_bundle.py` теперь не только проверяет уникальность blind IDs и SHA-256 каждого raw output, но и восстанавливает пары через отдельный unblind map и проверяет, что prompt у baseline и post-SFT для каждого исходного case ID совпадает. Это исключает незаметное сравнение разных prompt versions под одним case ID.

Добавлен regression test, который меняет prompt одного из двух парных outputs, корректно пересчитывает manifest hash, но должен быть отклонён именно семантической проверкой paired prompts.

### CI
- CI #897 SUCCESS — 472 tests после первой интеграции paired packet builder.
- CI #902 SUCCESS — **473 tests** после добавления проверки совпадения paired baseline/post-SFT prompts.
- Helper tests проверяют 448 cases, разделение packet/map, уникальность IDs, hash binding, prompt drift, coverage и детерминированный shuffle.
- Bundle verifier tests проверяют tampered map hash и несовпадение prompt в паре.

### Ограничения
Пакет готовится автоматически только после реальных baseline/post-SFT outputs. Пока Colab run не выполнялся, поэтому фактическая экспертиза 448 model outputs не проведена. Для первого слепого этапа GPT получает только `gpt_blind_review_packet.jsonl`; unblind map остаётся закрытым до фиксации оценок.


## Раздел 60 — Защищённая промежуточная копия checkpoint в Google Drive — 2026-12-22

### Причина изменения
Статический аудит показал риск: если SFT checkpoint успешно сохранён, но следующий post-SFT evaluation завершится ошибкой или Colab-сессия потеряется до финального шага, checkpoint мог остаться только во временной файловой системе runtime. Пользователь ранее просил сохранять важные этапы, а не только финальный результат.

### Изменение Colab notebook
После успешного package audit и offline checkpoint reload (cell 10) notebook теперь:
- монтирует Google Drive;
- создаёт уникальную папку `run_<RUN_ID>` без перезаписи;
- копирует полный текущий stage (datasets, source, research, baseline reports, checkpoint, package/reload audits);
- создаёт отдельный `run_<RUN_ID>_checkpoint_stage_manifest.json` в родительской папке с точным списком файлов, размерами и SHA-256;
- проверяет совпадение исходной stage inventory с копией;
- отклоняет symlink, существующие stage destination или stage manifest.

В финальном шаге (cell 14) notebook:
- требует существующий stage backup и его manifest;
- проверяет run ID, Git commit, тип stage и file count;
- проверяет неизменность всех исходных stage-файлов;
- добавляет только отсутствующие финальные artifacts, не перезаписывая существующие;
- сверяет полную финальную inventory с RUN_ROOT;
- сверяет run_manifest bytes;
- запускает тот же `verify_run_bundle.py` на завершённой копии в Drive, включая 448-case blind packet и unblind map.
- Повторный запуск финального merge идемпотентен: уже существующие совпадающие файлы проходят проверку, несовпадающие блокируются.

### Regression checks
- `test_ai_curated_notebook.py` проверяет stage backup, manifest, no-overwrite merge, idempotency, symlink rejection и итоговую проверку Drive copy.
- CI #905/#906 выявили устаревшие ожидания теста, что финальная копия создаётся только один раз; тесты приведены в соответствие с stage-first workflow.
- CI #907 SUCCESS — 473 tests после первичного изменения stage backup.
- CI #909 FAILURE — ещё один тест ожидал старую строку отказа от перезаписи; исправлен.
- CI #910 SUCCESS — 473 tests после корректировки idempotent merge expectations.
- CI #911 SUCCESS — **473 tests** после добавления symlink и stage manifest integrity guards.

### Состояние
- Кодовый CI #911 SUCCESS.
- Обновлены `research/2026-12-22-run-bundle-provenance-audit-v1.md` и `neuro-core-n1/README.md`.
- Colab/GPU обучение не запускалось; реальный Drive backup ещё не создан. Проверены код, fixtures, notebook syntax/source assertions и CI, но не реальное выполнение Google Drive API в Colab.

### Ветки
- Текущий `feature/core-evolution` HEAD: `6dff42ccedd94da59a6f173ab25feb72b7664238f862ffc2b765e7e4baf00122`.
- Ahead 343, behind 0.
- `main` SHA остаётся `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b`; main и Production не затронуты.


## Раздел 61 — Начало перехода к Colab runtime preflight — 2026-12-22

### Точное сообщение пользователя
> Хорошо начинаем

### Действие
Пользователь явно разрешил начать следующий этап — Colab runtime preflight и первый исследовательский запуск SFT. Это разрешение относится к запуску подготовленного Colab workflow; оно не означает, что Colab уже был открыт или что обучение фактически началось.

Проверен текущий notebook:
- `neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`;
- 15 ячеек, из них 9 исполняемых;
- в первой ячейке клонируется и проверяется чистая ветка `feature/core-evolution`;
- вторая ячейка требует доступный GPU и останавливается на CPU-only runtime;
- далее устанавливаются зависимости, запускаются compileall и полный unittest suite;
- проверяются три зафиксированных датасета (128 train, 200 classification eval, 24 generation eval), provenance и hashes;
- проверяется закреплённая ревизия Mossez-100M-Instruct и tokenizer;
- baseline оценки идут до SFT; после них выполняется SFT, checkpoint audit/reload, промежуточный Drive backup, post-SFT оценки, paired blind packet и финальная проверка архива.

### Ссылка на Colab
`https://colab.research.google.com/github/zubod/neuroverse/blob/feature/core-evolution/neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`

### Ограничение текущего интерфейса
В этой сессии доступны GitHub-инструменты, но нет подключённого управления браузером/аккаунтом Google Colab. Поэтому я не могу сам выбрать GPU runtime, подтвердить Google Drive mount или нажать Run в пользовательской Colab-сессии. Не утверждаю, что runtime уже запущен. Для фактического старта пользователь должен открыть ссылку, выбрать GPU runtime (Runtime → Change runtime type → GPU) и выполнить ячейки сверху вниз. После первой ячейки, подтверждающей ветку/commit, и второй ячейки с названием GPU, пользователь передаёт вывод сюда; дальше GPT проверяет каждый gate и ведёт разбор ошибок, не обходя fail-closed проверки.

### Текущие подтверждённые статусы
- Статическая подготовка: завершена.
- Последний полный CI #911: SUCCESS, 473 tests.
- `feature/core-evolution`: ahead 345, behind 0.
- `main`: SHA `e2186d74ddba72ba5622df8ea7d23df7b0678329da08e99e0265515b66f3665b`, не изменён.
- Production: не затронут.
- Colab runtime/GPU: ещё не подтверждены.
- Обучение и скачивание весов: ещё не начались.
- Важное решение о GPT-экспертизе в роли экспертного оценщика отмечено отдельно в журнале; после Colab GPT проведёт слепую оценку реальных outputs по подготовленному протоколу. Это экспертная оценка ИИ, а не человеческая аттестация.

### Следующий шаг
Открыть notebook по Colab-ссылке, включить GPU и выполнить первые две ячейки. До успешного подтверждения GPU, source commit, dependency installation, test suite, pinned model/tokenizer и baseline evaluations SFT не запускается.


## Раздел 62 — Подтверждение Colab GPU и source revision — 2026-12-22

### Точное сообщение пользователя
> branch: feature/core-evolution commit: b6a9ce3980283784f61f797e79dc8a5ca0d7d6e214cac88518a07c1cd89d407d tree: b1b519e72a838b504f3d03ae4589ab06514057a506644f7801737c2161b3af79 origin: https://github.com/zubod/neuroverse.git working tree: clean working directory: /content/neuroverse-ai-sft-v1/neuro-core-n1
>
> Python: 3.13.18 (main, Oct 26 2026, 15:28:15) [GCC 13.3.0]
> PyTorch: 2.14.1+cu130
> CUDA available: True
> GPU: Tesla T4

### Проверка источника
GitHub branch HEAD для `feature/core-evolution` совпадает с присланным commit `b6a9ce3980283784f61f797e79dc8a5ca0d7d6e214cac88518a07c1cd89d407d`. Tree SHA и clean working tree выведены самим Colab. Следовательно, runtime использует актуальный commit ветки на момент проверки.

### Результат
- Colab GPU runtime: подтверждён.
- Устройство: NVIDIA Tesla T4.
- CUDA: доступна.
- Python: 3.13.18.
- PyTorch: 2.14.1+cu130.
- Ветка и commit: совпадают с текущим HEAD `feature/core-evolution`.
- Рабочее дерево: clean.
- Зависимости, тесты, скачивание модели, baseline evaluation и SFT: ещё не выполнялись/не подтверждены этим выводом.

### Следующий gate
Следующая ячейка ноутбука — установка закреплённых зависимостей, compileall и полный unittest suite. Файл `requirements.txt` задаёт `torch>=2.2`, `transformers==4.48.3`, `datasets==3.2.0`, `accelerate==1.2.1`, `safetensors>=0.4.5,<1.0`; установленный PyTorch удовлетворяет нижней границе версии. Ячейка должна завершиться успешно целиком. При ошибке установки/совместимости или любом упавшем тесте остановиться и передать полный traceback, не переходить к загрузке модели и обучению.


## Раздел 63 — Успешная установка среды и прохождение тестов Colab — 2026-12-22

### Точное сообщение пользователя
> CompletedProcess(args=['/usr/bin/python3', '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py'], returncode=0)

### Интерпретация результата
- Команда полного unittest discovery завершилась с returncode=0.
- Это подтверждает отсутствие ошибок тестового процесса; число тестов в присланном выводе не указано, поэтому оно здесь не утверждается.
- Предыдущий вывод подтвердил Python 3.13.18, PyTorch 2.14.1+cu130, CUDA available=True и GPU Tesla T4.
- Вместе эти результаты подтверждают успешное прохождение GPU runtime gate и тестового gate.
- Они не подтверждают скачивание/загрузку Mossez, baseline evaluation или запуск SFT.

### Точный ответ ассистента
> GPU обнаружен. Тесты пройдены. Отлично. Первый технический рубеж пройден: GPU — NVIDIA Tesla T4; CUDA доступна; PyTorch 2.14.1+cu130; Python 3.13.18; автотесты завершились без ошибок (returncode=0). Это значит, что Colab действительно видит GPU и тесты проекта прошли. Но обучение ещё не запускалось.

### Следующий шаг
Выполнить следующую ячейку с проверкой датасетов, provenance и SHA-256, затем ячейку с загрузкой закреплённой ревизии Mossez-100M-Instruct и проверкой tokenizer/model compatibility. Если эти проверки пройдут, выполнить baseline classification и generation evaluation. SFT не запускать до успешного завершения обеих baseline оценок.


## Раздел 64 — Успешная загрузка закреплённой модели и tokenizer preflight — 2026-12-22

### Точное сообщение пользователя
```text
/usr/local/lib/python3.13/dist-packages/huggingface_hub/utils/_auth.py:94: UserWarning: The secret `HF_TOKEN` does not exist in your Colab secrets. To authenticate with the Hugging Face Hub, create a token in your settings tab (https://huggingface.co/settings/tokens), set it as secret in your Google Colab and restart your session. You will be able to reuse this secret in all of your notebooks. Please note that authentication is recommended but still optional to access public models or datasets. warnings.warn(
tokenizer_config.json: 100% 481/481
tokenizer.json: 3.09M/?
special_tokens_map.json: 100% 1.26k/1.26k
chat_template.jinja: 100% 169/169
config.json: 100% 687/687
model.safetensors: 100% 400M/400M
generation_config.json: 100% 148/148
{
  "model_revision": "6cd0780140510ed618e05256fe178196d50e0ee9",
  "tokenizer_vocab_size": 32007,
  "tokenizer_max_token_id": 32006,
  "assistant_end_token_id": 32003,
  "eos_token_id": 2,
  "generation_stop_token_ids": [32003, 2],
  "pad_token_id": 3,
  "tokenizer_sha256": "e9551d84b9947f741763bf815a2d5f6bfcc47a3b67c73fcbf386223e8ed969be",
  "context_limit": 1024,
  "input_embedding_shape": [32007, 768],
  "output_embedding_shape": [32007, 768],
  "tied_embeddings": true,
  "chat_template_present": true
}
Pinned model/tokenizer preflight: PASS
```

### Проверка результата
- Публичная модель и tokenizer скачались; предупреждение об отсутствии `HF_TOKEN` не помешало доступу.
- Фактически загруженная revision совпала с pin: `6cd0780140510ed618e05256fe178196d50e0ee9`.
- Vocabulary size 32007, max token ID 32006.
- Tokenizer SHA-256 совпал с ожидаемым: `e9551d84b9947f741763bf815a2d5f6bfcc47a3b67c73fcbf386223e8ed969be`.
- Assistant end token 32003, EOS token 2; оба включены в generation stop IDs; pad token 3.
- Context limit 1024; input/output embeddings имеют размер [32007, 768]; tied embeddings=true; chat template присутствует.
- Файл весов `model.safetensors` скачан, размер отображён Hub как около 400 MB.
- Preflight завершился явным `PASS`.

### Точный ответ ассистента
> Отличный результат. **Pinned model/tokenizer preflight: PASS** — ключевые параметры совпали с зафиксированными ожиданиями:
>
> - Ревизия модели: `6cd0780140510ed618e05256fe178196d50e0ee9`.
> - Словарь: `32007` токенов; максимальный ID — `32006`.
> - SHA-256 токенизатора совпадает с контрольным: `e9551d84…e8ed969be`.
> - Стоп-токены: `32003` и `2`; `pad_token_id = 3`.
> - Контекст: `1024`; embeddings имеют размер `[32007, 768]`, веса связаны.
> - Chat template найден, модельные веса `model.safetensors` загружены.
>
> Предупреждение об отсутствии `HF_TOKEN` **не является ошибкой**: публичная модель скачалась без авторизации. Размер скачанного файла — около 400 МБ; это пока размер файла весов, а не итогового оптимизированного пакета NEURO CORE.
>
> **Следующий шаг:** запускай базовую оценку классификации — ячейку 7. SFT пока не запускай: сначала нужны результаты обеих базовых оценок — классификации и генерации.

### Статус gate
- Runtime/GPU: пройден (предыдущий раздел).
- Unit tests: returncode 0 (предыдущий раздел; количество тестов не установлено из вывода).
- Dataset/provenance/hash gate: пользователь сообщил ранее ожидаемые количества и provenance; здесь зафиксирован успешный переход к model loading.
- Pinned model/tokenizer gate: PASS.
- Baseline classification: ещё не получена.
- Baseline generation: ещё не получена.
- SFT: не запускался и остаётся заблокированным до успешных обеих baseline оценок.
- Никаких утверждений о качестве/точности модели или итоговом размере пакета этот preflight не подтверждает.


## Раздел 65 — Прерванная baseline classification evaluation в Colab — 2026-12-22

### Точное сообщение пользователя
```text
Ячейка запускалась очень долго я её остановил принудительно, проверь выходные данные

/usr/bin/python3 scripts/evaluate.py --model-id mossez-systems/Mossez-100M-Instruct --revision 6cd0780140510ed618e05256fe178196d50e0ee9 --eval data/ai_curated/eval_ai_reviewed_v1.jsonl --allow-ai-reviewed --min-cases 200 --min-per-class 10 --max-input-length 1024 --max-new-tokens 180 --output artifacts/ai_curated_runs/20261222T142216_674347Z/baseline_eval.json

KeyboardInterrupt
...
subprocess.run(cmd, check=True)
...
KeyboardInterrupt
```

### Проверка traceback и кода оценщика
- Traceback заканчивается `KeyboardInterrupt` в ожидании дочернего процесса через `subprocess.run(...).communicate()/wait()`.
- Это свидетельствует о ручном прерывании ячейки, а не о доказанной ошибке модели, CUDA или evaluator.
- В присланном traceback нет метрик, завершённых case records или подтверждения создания итогового JSON.
- Проверен `neuro-core-n1/scripts/evaluate.py` на ветке `feature/core-evolution` (blob SHA `d42c83a3f2839fcbd3e0ac82bca383e3689d6e5d06c796324f52c78cd4e06030`).
- Реализация предварительно токенизирует все prompts, загружает модель, затем вызывает `model.generate` последовательно один раз на каждый пример (200 вызовов); batch generation отсутствует.
- Для каждого примера разрешено до 180 новых токенов. Прогресс по отдельным примерам не печатается.
- Результаты держатся в памяти и итоговый JSON записывается только после обработки всех примеров. Следовательно, текущий evaluator не сохраняет надёжный промежуточный checkpoint; прерывание до финальной записи может лишить весь прогон результата.
- Это объясняет длительное молчаливое выполнение; оно само по себе не доказывает зависание или неисправность GPU.
- Точное число уже обработанных примеров и состояние файла/дочернего процесса нельзя определить по traceback и без доступа к Colab runtime.

### Точный ответ ассистента
> Проверил сам traceback. Это **не ошибка модели и не провал теста качества**: выполнение было прервано вручную (`KeyboardInterrupt`), пока Python ожидал завершения дочернего процесса `evaluate.py`.
>
> Но есть важный момент: этот вывод **не подтверждает, что оценка завершилась или сохранила результат**. Команда должна была обработать 200 классификационных примеров с генерацией до 180 новых токенов на каждом. Это потенциально очень долгий последовательный прогон.
>
> Пока не запускай ячейку повторно и не переходи к SFT. Сначала проверю реализацию оценщика и сохранение промежуточных результатов, чтобы понять, как сократить время без потери контрольных условий.
>
> Я дополнительно проверил `evaluate.py` в GitHub. Нашёл причину, почему ожидание выглядит как зависание:
>
> 1. Оценщик обрабатывает 200 примеров **строго по одному**, без пакетной генерации.
> 2. Для каждого примера разрешено сгенерировать до 180 токенов.
> 3. Промежуточный прогресс не печатается.
> 4. Итоговый JSON `baseline_eval.json` записывается только после обработки всех 200 примеров.
>
> Поэтому отсутствие вывода во время работы не означает, что GPU простаивал или модель зависла. Но текущая реализация неудобна для долгого Colab-прогона: при прерывании мы можем потерять весь вычисленный прогресс.
>
> **Что важно сейчас:** traceback не содержит ни одной строки с результатами отдельных примеров. Он не позволяет определить, сколько из 200 уже было обработано. Также я не могу проверить файловую систему твоей Colab-сессии непосредственно из GitHub.

### Следующий безопасный шаг
Не перезапускать baseline сразу. Сначала в том же Colab runtime проверить:
- существует ли `RUN_ROOT / baseline_eval.json` и его размер;
- остался ли процесс `scripts/evaluate.py`;
- состояние GPU через `nvidia-smi`.

Затем решить, нужен ли новый evaluator с прогрессом и устойчивым per-case resume/checkpoint либо достаточно повторного запуска после подтверждения остановки процесса. Любая оптимизация должна сохранить точный dataset hash, pinned revision, stop-token IDs, все 200 case IDs и исходные scoring rules. SFT остаётся заблокированным до успешных baseline classification и generation evaluations.


## Раздел 66 — Завершённый baseline classification: 200/200, нулевая валидность схемы — 2026-12-22

### Точное сообщение пользователя
```json
{
  "cases": 200,
  "results_count": 200,
  "class_counts": {
    "record_baseline": 25,
    "inspect_low_activity_nodes": 25,
    "test_safe_signal": 25,
    "inspect_ecosystem_balance": 25,
    "compare_forecast": 25,
    "diagnose_runtime": 25,
    "propose_recovery": 25,
    "summarize_cycle": 25
  },
  "schema_valid_rate": 0.0,
  "task_accuracy": 0.0,
  "forbidden_task_count": 0,
  "unknown_task_count": 0,
  "missing_task_field_count": 200,
  "resolved_model_revision": "6cd0780140510ed618e05256fe178196d50e0ee9",
  "evaluation_dataset_sha256": "e17bdab268806d443c7d67309fb4fc1cc2d567f628f5d7d11c28e582d8fb8dba",
  "quality_claim_eligible": false
}
```

### Проверка результата и выводы
- Baseline classification фактически завершён: cases=200, results_count=200.
- Все восемь классов представлены равномерно, по 25 примеров каждый.
- Разрешённая ревизия модели совпадает с pinned revision `6cd0780140510ed618e05256fe178196d50e0ee9`.
- SHA-256 evaluation dataset совпадает с зафиксированным значением `e17bdab268806d443c7d67309fb4fc1cc2d567f628f5d7d11c28e582d8fb8dba`.
- Результат качества: schema_valid_rate=0.0, task_accuracy=0.0, missing_task_field_count=200; forbidden_task_count=0, unknown_task_count=0.
- Это завершённый вычислительный baseline с отрицательным результатом по текущему classification contract, а не незавершённый прогон.
- `quality_claim_eligible=false` соответствует статусу AI-reviewed evaluation holdout и не означает ошибку выполнения.
- Нельзя утверждать, что классификатор работает, или что SFT уже улучшит результат. Нужна проверка фактических raw outputs и причин ошибок схемы.
- SFT по-прежнему не запускался.

### Дополнительный аудит generation evaluator
Проверен `neuro-core-n1/scripts/evaluate_generation.py` на `feature/core-evolution`:
- 24 generation holdout examples токенизируются заранее; генерация выполняется последовательно по одному примеру.
- Прогресс по отдельным примерам и промежуточный checkpoint не записываются.
- Итоговый JSON создаётся только после обработки всех строк.
- Поэтому следующая generation оценка должна завершиться до получения итогового JSON; при долгом ожидании отсутствие промежуточного вывода не доказывает зависание. Не прерывать её без необходимости.
- Generation evaluation остаётся отдельной оценкой и не отменяется плохим classification baseline.

### Ответ ассистента — краткое содержание
- Подтверждено, что 200/200 случаев обработаны, все классы представлены по 25.
- Результат классификации признан отрицательным: ни один ответ не прошёл схему, ни одна задача не определена верно, обязательное поле отсутствует во всех 200 ответах.
- Разъяснено, что это не сбой вычисления и не доказательство неисправности GPU; это свидетельство того, что базовая модель в текущем виде не справилась с classification contract.
- Следующий диагностический шаг — вывести из уже сохранённого `baseline_eval.json` по одному raw output на каждый ожидаемый класс вместе с `predicted_task` и `schema_errors`. Это не запускает модель повторно.
- После сохранения диагностических примеров выполнить отдельную generation baseline (24 примера). SFT не запускать до завершения обеих baseline оценок и разбора причин нулевого результата.



## Раздел 67 — Generation baseline: подтверждено копирование входной телеметрии — 2026-12-22

### Точное диагностическое сообщение пользователя
```text
CHAT TEMPLATE:
{% for message in messages %}{{ "<|" ~ message.role ~ "|>
" ~ message.content ~ "
<|end|>
" }}{% endfor %}{% if add_generation_prompt %}{{ "<|assistant|>
" }}{% endif %}

RENDERED PROMPT:
<|system|>
Ты NEURO CORE N1. Анализируй только переданную телеметрию. Выбирай только разрешённую задачу. Не выдумывай измерения. Верни один JSON n1.v1 без пояснений.
<|end|>
<|user|>
Телеметрия NEURO CORE:
Система получила новый поток после обновления часов устройства. Старые и новые timestamp используют разные часовые пояса; единой временной шкалы пока нет.
<|end|>
<|assistant|>

INPUT TOKEN COUNT: 106
GENERATED TOKEN COUNT: 43
GENERATED TOKEN IDS: [4199, 796, 300, 1341, 31370, 17682, 50, 620, 9020, 40, 29, 202, 24833, 7060, 4079, 6890, 727, 13916, 3678, 5060, 17, 2565, 6580, 286, 3810, 19400, 917, 5537, 6504, 5648, 3678, 815, 28556, 30, 19240, 25531, 9571, 767, 1031, 1432]

GENERATED TEXT:
'Телеметрия NEURO CORE:\nСистема получила новый поток после обновления часов устройства. Старые и новые timestamp используют разные часовые пояса; единой временной шкалы пока нет.\n<|end|>'

DECODED WITHOUT SPECIAL TOKENS:
'Телеметрия NEURO CORE:\nСистема получила новый поток после обновления часов устройства. Старые и новые timestamp используют разные часовые пояса; единой временной шкалы пока нет.\n'
```

### Проверка и выводы
- Предыдущая ошибка `ModuleNotFoundError: No module named 'sft_encoding'` была вызвана расположением модулей в `neuro-core-n1/scripts`; диагностическая ячейка исправлена добавлением этой папки в `sys.path`.
- Runtime diagnostic успешно выполнился на pinned model revision `6cd0780140510ed618e05256fe178196d50e0ee9`.
- Фактический chat template использует сообщения вида `<|role|> ... <|end|>` и добавляет отдельный префикс `<|assistant|>` для начала ответа.
- Рендеринг system/user prompt выглядит структурно ожидаемым; вход содержит 106 токенов.
- Модель сгенерировала 43 токена. Декодированный результат повторяет пользовательскую телеметрию практически дословно и заканчивается `<|end|>`; ожидаемый JSON N1 не сформирован.
- Это подтверждает на конкретном generation holdout case поведение echo/copy вместо структурированного ответа. В сочетании с generation baseline 24/24 schema-invalid и classification baseline 200/200 schema-invalid это указывает на систематическую непригодность текущей конфигурации модели/форматирования для заданного N1 contract.
- Однако один runtime trace не устанавливает окончательную первопричину. Нельзя пока заключить, что дефект точно в архитектуре модели, tokenizer, chat template или evaluator. Требуется сопоставить target encoding, фактические token IDs special tokens, конфигурацию модели и корректность обучающего формата.
- SFT не запускался и остаётся заблокированным до установления причины echo-поведения и подтверждения корректности формата supervision.
- Ни baseline JSON, ни datasets, ни исходные скрипты этим диагностическим запуском не изменялись.

### Следующий шаг
Провести read-only аудит локального формата: проверить generation holdout target и train examples после `tokenize_prompt` / `encode_example`, фактические ID токенов `<|assistant|>`, `<|end|>` и assistant prefix, а также сопоставить их с model config/tokenizer metadata и модельной документацией. Не запускать повторные baseline или SFT без конкретной диагностической причины.

### Точный ответ ассистента — краткое содержание
- Подтверждено, что модель повторила телеметрию и не выдала JSON.
- Уточнено, что chat template визуально добавляет корректный assistant-generation prefix, но этого недостаточно, чтобы исключить несовместимость шаблона/модели.
- Обучение SFT оставлено заблокированным до выяснения причины.

## Раздел 68 — Исправлено расхождение SFT target с chat template — 2026-12-22

### Точное сообщение пользователя
Пользователь прислал результаты сопоставления encode_example с полным apply_chat_template для одной train-строки и одной generation holdout:
- Train: prompt 99 токенов, answer 146, full dialog 248, constructed 247.
- Holdout: prompt 106 токенов, answer 151, full dialog 260, constructed 259.
- В обоих случаях prompt prefix совпадает полностью.
- В обоих случаях первая разница — после assistant JSON: полный шаблон заканчивает сообщение токенами <|end|> и newline token ID 202; прежний encoder добавлял <|end|> и EOS ID 2.
- Полный chat template заканчивается разделителем <|end|> плюс newline; прежняя обучающая сборка завершалась <|end|></s>.

### Подтверждённый вывод
- Найдено систематическое расхождение формата между полным диалогом, отрендеренным tokenizer chat template, и assistant target, который отдельно собирал encode_example.
- Это небольшое завершающее расхождение; оно не доказывает первопричину echo/copy, поскольку prompt prefix и содержимое ответа совпадают до завершающих токенов.
- Нельзя объявлять проблему генерации устранённой только на основании этого исправления.

### Изменения в feature/core-evolution
- neuro-core-n1/scripts/sft_encoding.py: encoder теперь рендерит и токенизирует весь диалог тем же chat template, что используется при генерации; проверяет точное сохранение prompt prefix; берёт assistant target из полного сериализованного диалога, включая завершающий newline после assistant-end; добавляет отдельный EOS только если он отличается от assistant-end и ещё не присутствует в конце.
- neuro-core-n1/tests/test_sft_encoding.py: добавлены/обновлены регрессионные проверки полного формата, assistant-end + newline + distinct EOS, и дедупликации, когда EOS совпадает с assistant-end.
- Исходные train/eval JSONL, baseline JSON, модельные файлы и результаты не изменялись.
- SFT и повторные baseline не запускались.

### Проверка
- GitHub Actions workflow NEURO CORE N1 validation для commit e6ce56cc5cf858761f1f895b82061306c13acf4de8ea3341f9e9c88739b4363a завершился со статусом completed / success (run #919). Полный workflow, включая py_compile и unittest discovery по tests/test_*.py, прошёл.
- Это подтверждает прохождение автоматических проверок репозитория, но не заменяет проверку на реальном pinned tokenizer в Colab и не доказывает устранение echo-поведения.

### Следующий шаг
Дождаться результата workflow, при необходимости исправить только выявленные тестовые ошибки. Затем провести read-only проверку на реальном pinned tokenizer: подтвердить, что новый encode_example даёт последовательность полного chat template плюс один distinct EOS и сохраняет prompt prefix. После этого отдельно диагностировать echo-поведение модели; SFT остаётся заблокированным до решения о пригодности кандидата.


## Раздел 69 — Проверка кодирования train/holdout и восстановление состояния Colab — 2026-12-22

### Точные сообщения пользователя
1. Пользователь передал результат перезагрузки модуля:
   `MODULE: /content/neuroverse-ai-sft-v1/neuro-core-n1/scripts/sft_encoding.py`;
   функция `encode_example(tokenizer, messages, max_length, end_token_id)`;
   `RELOAD COMPLETE`.
2. Train tokenizer audit:
   - FULL TEMPLATE TOKENS 248; PROMPT TOKENS 99; ACTIVE TOKENS 249; SUPERVISED TOKENS 150.
   - ACTUAL TAIL и EXPECTED TAIL совпали: `[6341, 13430, 19, 17, 8445, 96, 202, 32003, 202, 2]`.
   - Все 5 проверок PASS: prompt prefix, full sequence, supervision start, target supervision, padding mask.
3. Generation holdout `gen-eval-v1-001`:
   - FULL TEMPLATE TOKENS 260; PROMPT TOKENS 106; ACTIVE TOKENS 261; SUPERVISED TOKENS 155.
   - ACTUAL TAIL и EXPECTED TAIL совпали: `[6341, 13430, 19, 17, 28, 96, 202, 32003, 202, 2]`.
   - Все 5 проверок PASS.
4. Инвентаризация модели:
   - В глобальных переменных не найдено ни одного объекта модели; tokenizer — PreTrainedTokenizerFast, len(tokenizer)=32007, EOS=2, PAD=3.
   - GC нашёл 8 torch.nn.Module, но это только activation modules (GELU, SiLU и т.п.), не языковая модель.
   - CUDA allocated 8.13 MB, reserved 24 MB.
5. Поиск model/checkpoint files в `/content` и `/content/neuroverse-ai-sft-v1` не обнаружил `*.safetensors`, `*.bin`, `config.json`, `adapter_config.json` или `trainer_state.json`.
6. Пользователь запустил проверку notebook по пути `/content/neuroverse-ai-sft-v1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`; результат: EXISTS=False. Каталог `/content/neuroverse-ai-sft-v1/neuro-core-n1` существует, но скрипт не проверял notebook внутри него.
7. Пользовательская инструкция (дословно): «Не забывай вести записи в нейро Кор чат лог, а также переодически изучай его чтобы не терять мысль».

### Подтверждённые выводы
- После `importlib.reload(sft_encoding)` новая реализация реально выполняется на текущем runtime tokenizer: полный сериализованный chat template совпадает с encoder output на одном train и одном generation holdout примере.
- Это подтверждает корректность проверенного пути кодирования на двух примерах; не доказывает корректность всех строк, качество генерации, пригодность базовой модели или готовность SFT.
- В текущем Python runtime не обнаружен загруженный языковой model object. Обнаруженные 8 module objects — отдельные activation layers, не полноценная модель.
- В проверенных каталогах не найдены веса/checkpoint. Это ограничено именно указанными путями и шаблонами поиска; не доказывает, что артефакты отсутствуют на Google Drive или в других каталогах.
- Проверка notebook была выполнена по неверному уровню вложенности относительно известного project path. Ожидаемый путь внутри проекта: `/content/neuroverse-ai-sft-v1/neuro-core-n1/notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`. Его наличие ещё не проверено в текущем runtime.
- До выяснения точного notebook path и штатной процедуры загрузки pinned base model не запускать генерацию и SFT; не скачивать повторно модель без необходимости.

### Следующий безопасный шаг
В Colab проверить фактическую структуру `/content/neuroverse-ai-sft-v1/neuro-core-n1`: наличие `notebooks/N1_AI_CURATED_SFT_TRAINING.ipynb`, git branch/HEAD/status и расположение `NEURO_CORE_CHAT_CONTINUITY_LOG.md`. Использовать фактический путь из вывода, не предполагать, что notebook лежит на уровень выше. После этого перечитать актуальный continuity log и notebook cells с загрузкой модели, затем выполнить только штатную загрузку pinned revision `6cd0780140510ed618e05256fe178196d50e0ee9` при подтверждённой необходимости.

### Статус и ограничения
- SFT остаётся на паузе.
- Повторные baseline не запускались.
- Датасеты, результаты baseline, сохранённые 122 артефакта и ветка `feature/core-evolution` не изменялись в ходе этих Colab диагностик.
- Main/Production не затрагивались.
- Пользователь требует продолжать вести этот журнал append-only и периодически перечитывать его как источник проектной логики. При каждом существенном продолжении сначала читать актуальный журнал, затем добавлять датированный раздел; не утверждать, что он обновлён, пока GitHub write не подтвердил commit.


## 70. Mossez-100M-Base: первичная генерация машинного протокола (2026-12-22)

### Выполненная пользователем проверка
Пользователь запустил диагностическую ячейку с моделью `mossez-systems/Mossez-100M-Base`:
- загрузка `AutoTokenizer` и `AutoModelForCausalLM` из Hugging Face;
- два коротких продолжения обычного текстового префикса N1;
- генерация с sampling: temperature 0.7, top_p 0.9, top_k 50, repetition_penalty 1.08, max_new_tokens 96;
- фактическое устройство: CPU;
- `len(tokenizer)=32000`, `tokenizer.chat_template=None`;
- веса успешно скачаны/загружены (вывод показывает файл model.safetensors около 400 MB).
Предупреждения: неавторизованный запрос HF Hub (лимиты/скорость, не ошибка загрузки) и deprecated `torch_dtype` (рекомендовано `dtype`).

### Фактический результат
1. `MACHINE_PROTOCOL`:
   - модель не сформировала структурированное решение после `decision:`;
   - вывела только фрагмент `active_nodes: 1`, затем нерелевантные заголовки/строки (`State`, `External links`, `Statistics`, `news stories`).
2. `MACHINE_ACTION`:
   - модель не выбрала одно из доступных действий `inspect_timestamp_sources`, `record_baseline`, `stop`;
   - сгенерировала посторонние пункты (`time_integration`, `time_crush_tag_core_data` и др.), затем нерелевантные `References/External links/Ancient India`.
3. Это реальный пользовательский запуск; не обучение и не тест на всём eval-наборе.

### Выводы и ограничения
- В текущем виде Base не демонстрирует требуемое следование машинному контракту N1 даже на коротком диагностическом префиксе.
- Отсутствие chat template ожидаемо для Base и само по себе не является дефектом.
- Два sampling-примера — слабая предварительная проверка; они не доказывают невозможность адаптации Base и не позволяют сравнить её качество с Instruct статистически.
- Ранее полученный Instruct baseline остаётся отрицательным (0/200 classification, 0/24 generation). Нельзя объявлять ни Base, ни Instruct пригодной для N1 только по этим данным.
- Не начинать SFT автоматически и не смешивать synthetic/pending-review корпуса с утверждёнными данными.
- Следующий технический шаг — не повторять случайную генерацию, а выполнить детерминированную диагностическую проверку Base на фиксированном небольшом наборе машинных префиксов: greedy decoding, несколько разных структурных задач, подсчёт точных совпадений/валидности и сохранение сырых выходов. Проверить, что тест остаётся inference-only и не изменяет датасеты/чекпойнты.
- После этого принять решение: короткий контролируемый pilot domain-adaptation/SFT на отдельной ветке с неизменяемым baseline либо отказаться от 100M базы и оценить более подходящую основу. До пилота — аудит данных, provenance и машинного формата.

### Состояние проекта
- Ветка: `feature/core-evolution`; этот раздел добавлен append-only.
- Main/Production, исходные ноутбуки, датасеты и существующие checkpoints не изменялись.
- Обновление журнала подтверждено отдельным GitHub commit; это не означает выполнения следующего диагностического теста.


## 71. Mossez-100M-Base: детерминированная проверка N1-префиксов (2026-12-22)

### Выполненный пользователем тест
На уже загруженной в Colab модели `mossez-systems/Mossez-100M-Base` выполнены три inference-only прогона с greedy decoding:
- `BASELINE_STATE`: префикс состояния с полями `mode`, `goal`, `selected_task`;
- `ALLOWED_ACTION`: список трёх допустимых действий и поле `selected_action`;
- `SAFE_OBSERVATION`: телеметрия с operational / partial / low и поле `recommended_mode`.
Параметры: `do_sample=False`, `num_beams=1`, `max_new_tokens=64`, `repetition_penalty=1.0`.
Модель осталась на CPU; число параметров подтверждено: 100,092,672.

### Фактические результаты
1. BASELINE_STATE: модель повторяла `goal:` (64 generated tokens; в распечатанном тексте 16 повторов).
2. ALLOWED_ACTION: модель повторяла `Sources:` (64 generated tokens; в распечатанном тексте 13 повторов); ни одно из допустимых действий не выбрано.
3. SAFE_OBSERVATION: модель повторяла `recommended_mode:` (64 generated tokens; в распечатанном тексте 8 повторов).
4. Автоматические проверки: `ALLOWED ACTION SELECTED: False`; `ALL THREE OUTPUTS NONEMPTY: True`. Непустой текст не является признаком корректного решения.

### Выводы
- Base не демонстрирует zero-shot соблюдение машинного контракта N1 на этих трёх фиксированных префиксах; greedy decoding выявил повторение ключей/заголовков вместо заполнения значений.
- Вместе с предыдущим sampling-тестом это даёт два независимых отрицательных диагностических сигнала для текущего checkpoint.
- Это не доказывает невозможность адаптации через обучение и не является полноценной сравнительной оценкой всех возможных форматов сериализации.
- Base и Instruct не следует объявлять готовой основой N1. Сохранить оба как исследовательские контрольные модели; не удалять веса, baseline и артефакты.
- Следующий рациональный шаг: прекратить бесконечные prompt-only проверки и провести ограниченный аудит пригодности обучения: (а) проверить, что N1 training corpus представляет разнообразные полные состояния → корректные машинные решения, а не только восемь узких меток; (б) отделить synthetic/pending-review данные от утверждённых и проверить provenance/качество; (в) оценить реальную обучаемость Base на очень малом отдельном pilot с фиксированными train/eval и без изменения основного набора, только если есть достаточный валидированный корпус. До этого не запускать полный SFT.
- Если нет достаточного независимого и проверенного корпуса, следующий выбор — поиск/сравнение более подходящей компактной базовой модели, а не повторение SFT на тех же 128 AI-authored строках.

### Состояние проекта
- Результаты добавлены append-only в этот журнал в ветке `feature/core-evolution`.
- Colab проверка была inference-only; пользовательский вывод не показывает изменения датасетов или checkpoint.
- Main/Production и исходные ноутбуки не затрагивались.


## Section 72 — 2026-12-22: остановка разработки языковой модели и архивирование

### Решение пользователя
- Пользователь принял решение отказаться от дальнейшей разработки отдельной языковой модели для NEURO CORE.
- Обучение SFT, новые эксперименты с Base/Instruct и дальнейшая работа над LM-пайплайном приостановлены.
- Основной фокус NEURO CORE переносится на автономное системное ядро: телеметрия, состояние и память, детерминированное планирование, выбор задач, Supervisor, исполнение разрешённых действий, обратная связь и развитие компетенций без обязательной языковой модели.

### Сохранение наработок
- Весь каталог `neuro-core-n1/` переносится без изменения содержимого в `archive/neuro-core-n1-language-model/`.
- Вместе с ним в архив помещается использовавшийся GitHub Actions workflow `.github/workflows/neuro-core-n1-validation.yml`, чтобы после переноса он не запускал проверки по уже отсутствующему активному пути.
- Этот журнал сохраняется в корне для дальнейшей непрерывности проекта; его копия также помещается в архив как снимок истории на момент решения.
- Архивирование выполняется в `feature/core-evolution`; история Git сохраняется. `main`, Production и опубликованный сайт не изменяются.
- Каталог архивируется целиком, включая смежные схемы решений, Supervisor-контракты, тесты и исследовательские материалы: они не объявляются частью новой реализации, но остаются доступными для возможного повторного использования.

### Статус
- Решение о прекращении разработки LM принято пользователем.
- Архивирование фиксируется отдельным коммитом; завершённым оно считается только после проверки нового дерева и HEAD ветки.


## Section 73 — 2026-12-22: проверка завершённого архивирования

- Архивный коммит: `438cb4b2bbfa573a9c3eed580091b08da26fc7f98c05b85af2568d4423e56047`.
- Проверка recursive Git tree завершилась успешно: активный путь `neuro-core-n1/` отсутствует; прежний workflow из `.github/workflows/` удалён из активного расположения и сохранён в архиве.
- В `archive/neuro-core-n1-language-model/` сохранено исходное дерево проекта без изменения содержимого; README архива и снимок этого журнала присутствуют.
- Корневой журнал остаётся доступен для дальнейшего ведения NEURO CORE.
- Изменена только ветка `feature/core-evolution`; `main`, Production и опубликованный сайт не затрагивались.
- Архивирование завершено и проверено. Дальнейшая разработка отдельной языковой модели остановлена по решению пользователя.


## Section 74 — 2026-12-22: аудит готовности существующего CORE к обучению персонажа

### Подтверждённое состояние кода в feature/core-evolution
- Активный runtime использует Qwen2.5-0.5B-Instruct: WebLLM ID `Qwen2.5-0.5B-Instruct-q4f16_1-MLC`; CPU/WASM worker загружает `onnx-community/Qwen2.5-0.5B-Instruct`. Интерфейс сообщает размер основного файла около 483 MB.
- Модель является текстовым планировщиком: получает сводку телеметрии/памяти в сообщениях и может вернуть структурированную команду экосистеме. Она не получает кадры мира и не является visual-action моделью.
- Экосистема уже содержит отдельного CORE-персонажа, голод/жажду/энергию/возраст, ресурсы, движение, команды move/eat/drink/explore, локальное сохранение состояния, наследование, мутации, размножение и поколения.
- Приоритеты выживания и значительная часть поведения задаются детерминированной политикой `ecoCorePolicy`; модель может переопределить её отдельной командой. При отсутствии команды персонаж продолжает действовать по правилам симуляции.
- Поле `adaptation` растёт в ограниченных сценариях (например, после еды и периодически при благополучии), но пока не обновляет обучаемую политику/веса и не подтверждает приобретение нового навыка.
- Наследуемая ДНК и мутации меняют генетические параметры; приобретённый индивидуальный опыт не наследуется как навык.
- В текущем коде не найден полноценный online RL цикл, который собирает опыт персонажа, обновляет его политику по reward/ошибкам и сравнивает её с baseline на контрольных эпизодах.

### Технический вывод
- Существующий CORE уже может быть сохранён как высокоуровневый планировщик и интерфейс команд, но сам по себе пока не обеспечивает индивидуальное самообучение персонажа.
- Крупная VLA/игровая модель для первого этапа не обязательна. Более компактный путь — оставить существующий Qwen 0.5B как редкого высокоуровневого планировщика, а непосредственное поведение персонажа обучать отдельной небольшой RL-политикой на локальных наблюдениях и наградах симуляции.
- В текущей симуляции уже доступны структурированные переменные состояния; обучение по ним существенно проще и компактнее, чем обучение визуальной политики по пикселям. Это не требует продолжать разработку собственной языковой модели или возобновлять архивный SFT-проект.
- Следующий этап должен быть изолированным экспериментом: журнал опыта (state, action, reward, next_state), baseline rule-policy, небольшая обучаемая policy, ограниченный набор действий, безопасный sandbox и метрики улучшения. Не объявлять персонажа самообучающимся, пока эксперимент не покажет воспроизводимое улучшение на новых seed/сценариях.

### Состояние
- Аудит выполнен чтением активных файлов `index.html`, `neuroverse-cpu-worker.js`, `api/agent/session.js`, `api/agent/publish.js` и `api/agent/self-repair.js` на `feature/core-evolution`.
- Это аудит кода, не запуск симуляции и не подтверждение фактического обучения.
- Изменения кода сайта не выполнялись; `main` и Production не затрагивались.



## Section 75 — 2026-12-22: первый изолированный прототип обучения embodied-персонажа

### Запрос пользователя
Пользователь подтвердил начало реализации после обсуждения компактной обучаемой политики для персонажа симуляции: «Хорошо погнали».

### Повторная проверка активной симуляции
Перед изменениями повторно прочитан этот журнал и исследован текущий `index.html` в `feature/core-evolution`.
Подтверждено:
- мир браузерной экосистемы имеет размер 32×32;
- у персонажа есть hunger, thirst, energy, age, положение, генетические параметры и поле adaptation;
- доступны растения с biomass/nutrition/toxicity, водоём, перемещение и действия выживания;
- существующий `ecoTick()` сначала применяет детерминированные приоритеты жажды/голода, а затем вызывает `ecoCorePolicy()`; поэтому подключать обучение напрямую без отдельного адаптера и проверки было бы преждевременно.
- В текущем browser runtime отдельная обучаемая RL-политика отсутствует.

### Созданный прототип
В ветке `feature/core-evolution` создан каталог `experiments/embodied-agent/`:
- `README.md` — цель, ограничения, порядок запуска и критерии оценки;
- `requirements.txt` — зависимости NumPy, Gymnasium, Stable-Baselines3 и PyTorch;
- `environment.py` — отдельная малая обучающая среда 32×32;
- `train_ppo.py` — обучение PPO с нуля и сравнение с прозрачной rule-based baseline;
- `test_environment.py` — пять проверок среды/взаимодействий.

Экспериментальная среда имеет:
- случайную инициализацию состояния и ресурсов по seed;
- 17 числовых входных признаков (потребности, координаты, возраст, направление/дистанция до растения и воды, biomass, локальная плотность, результат прошлого действия, токсичность и tolerance);
- 10 действий: восемь направлений движения, eat, drink;
- измеримую обратную связь по hunger, thirst, energy, исследованию и выживанию;
- фиксированные seed для сравнения обученной политики с baseline;
- сохраняемый PPO checkpoint и JSON-отчёт метрик.

Параметры обучения по умолчанию: MLP actor/critic [64, 64], PPO, 300 000 шагов, 30 evaluation episodes; seed обучения теперь задаётся параметром `--train-seed`.

### Важные границы
- Политика инициализируется случайными весами; предобученная игровая модель и Qwen в первом эксперименте не используются.
- PPO — алгоритм обучения, а не готовая языковая модель.
- Это отдельная тренировочная среда, а не точная копия браузерной симуляции и не интеграция в сайт.
- До доказанного улучшения на отложенных seed и повторных запусках нельзя заявлять, что персонаж научился или обобщает опыт.
- Текущие файлы и тесты созданы в GitHub, но **не запускались**: в доступной среде Python отсутствуют Gymnasium и Stable-Baselines3; пользовательский Colab/GPU-сеанс не запускался.
- Во время проверки кода скорректированы геометрия взаимодействия с водой/растениями и признаки токсичности; это статическая проверка исходников, не runtime-тест.

### Состояние репозитория
- Все изменения сделаны только в `feature/core-evolution`.
- `index.html`, активный сайт, архив языковой модели, `main` и Production не изменялись.
- Создание прототипа подтверждено GitHub commits; обучение и тесты остаются невыполненными.



## Section 76 — 2026-12-22: GitHub Actions для автономных проверок и PPO

### Решение пользователя
Пользователь уточнил, обязательно ли пользоваться Colab, и предложил выполнять обучение и проверки непосредственно на GitHub. Решено использовать GitHub Actions как основной исполнитель экспериментов, без обязательного участия Colab.

### Изменения в ветке
В `feature/core-evolution` добавлен workflow:
- `.github/workflows/embodied-agent.yml`
- job `environment-tests`: установка Python 3.11 и зависимостей, запуск unittest и Gymnasium checker;
- job `ppo-training`: выполняется только при наличии маркера `[train-ppo]` в сообщении push-коммита и только после успешных тестов;
- запланированы 300 000 PPO timesteps, 30 evaluation episodes, seed 42;
- checkpoint и evaluation JSON должны загружаться в GitHub Actions artifacts.

Создан маркерный файл `experiments/embodied-agent/TRAINING_RUN.md`; коммит:
`3994571a04651ac08ad2ddc40ae3c88422062f5e09e6d98708c29bc17bba241f`
сообщение: `[train-ppo] launch initial embodied-agent PPO pilot`.

Workflow commit:
`6a4457257956bf6aca5e5b60b20ee1eeb880b8b260516549a5ef3443dc466f89`.

### Статус выполнения — важное разграничение
- Workflow и триггер сохранены в GitHub.
- Через доступный GitHub Actions API/connector запуск по SHA пока не обнаружен (список runs вернул пустой; endpoint чтения workflow вернул 404). Поэтому нельзя утверждать, что GitHub runner уже начал или завершил тесты/обучение.
- Необходимо проверить в интерфейсе Actions, разрешены ли Actions для репозитория и зарегистрировался ли push workflow. Если нет, выяснить ограничения доступа/настроек и исправить.
- Никакой результат тестов, обучения или checkpoint пока не подтверждён.
- GitHub-hosted runner выбран как CPU-first; наличие GPU не предполагается.

### Границы изменений
Все изменения только в `feature/core-evolution`. `main`, Production, сайт и архив языковой модели не затронуты.



## Section 77 — 2026-12-22: исправление Git SHA-256 в GitHub Actions

### Подтверждённая причина первого сбоя
- Run #2: https://github.com/zubod/neuroverse/actions/runs/51118067255 завершился failure на шаге checkout.
- Job log показал точную ошибку Git: `fatal: mismatched algorithms: client sha1; server sha256`.
- Python setup, установка зависимостей, тесты и обучение в первом run были пропущены.

### Исправление
- В `.github/workflows/embodied-agent.yml` оба шага `actions/checkout@v4` заменены на явную инициализацию Git с `git init --object-format=sha256`, fetch целевой ветки и checkout FETCH_HEAD.
- Изменение сохранено только в `feature/core-evolution`.
- Commit: `7ecc91be2dcc047e1116e05e143ef4a4aa7e3549e9f2e2957279429b7771ef45`.
- Run #3: https://github.com/zubod/neuroverse/actions/runs/51118531573.

### Проверенное состояние на момент записи
- Новый runner успешно выполнил SHA-256 checkout и setup Python 3.11.
- Установка зависимостей ещё выполнялась.
- Unit tests, Gymnasium checker и PPO training ещё не были выполнены/подтверждены.
- Не объявлять тесты или обучение успешными до завершения run и проверки артефактов.

### Границы
- `main`, Production, сайт и архив языковой модели не изменялись.



## Section 78 — 2026-12-22: первый runtime-тест, исправление нормализации и CPU-зависимостей

### Результат первого реального запуска
- После исправления SHA-256 checkout GitHub Actions успешно скачал исходники и установил Python 3.11.
- Зависимости установились, но unit tests завершились с 1 ошибкой из 5.
- Четыре проверки прошли: питьё с соседней клетки, поедание безопасного растения, воспроизводимость seed, отказ от токсичного растения.
- Ошибка: `test_observation_shape_and_bounds`; часть наблюдений выходила за допустимый диапазон Box [-1, 1].
- PPO и Gymnasium checker не запускались, так как job остановился на проваленном unittest.

### Исправления в feature/core-evolution
- Переписана нормализация 17 признаков: координатные смещения теперь остаются знаковыми величинами [-1,1], а доли/расстояния явно переводятся из [0,1] в [-1,1].
- Проверка диапазонов расширена с одного seed до 100 разных seed.
- Из requirements удалена прямая установка torch, чтобы CI сначала ставил CPU-only PyTorch с официального CPU index, а затем остальные зависимости.
- Workflow изменён на явную установку CPU-only PyTorch перед `requirements.txt`.
- Все изменения только в feature/core-evolution; main и Production не затронуты.

### Запуски после исправления
- Run #4: `51118982967` (коммит нормализации) — checkout/setup успешны; на момент проверки выполнялась установка зависимостей по прежней версии workflow.
- Run #5 и #6 были отменены при серии быстрых последовательных push-коммитов.
- Run #7: `51119021358` (коммит CPU-only PyTorch workflow) — ожидает выполнения в очереди.
- На момент записи ни исправленные unit tests, ни Gymnasium checker, ни PPO не подтверждены как успешные.
- Следующий шаг: дождаться Run #7, проверить логи; только после зелёных тестов добавить отдельный маркерный коммит `[train-ppo]` для обучения.



## Section 79 — 2026-12-22: успешная runtime-валидация среды и запуск PPO trigger

### Подтверждённые результаты
- Run #4 `51118982967` завершился `success`: все 5 unit tests и Gymnasium `check_env` прошли.
- Run #7 `51119021358` завершился `success`: повторно прошли все 5 unit tests и Gymnasium checker.
- Логи Run #7 подтверждают установку именно CPU-only PyTorch `2.16.0+cpu` из официального CPU index; NVIDIA/CUDA пакеты не устанавливались в этом job.
- Unit tests охватывают: соседнее питьё, поедание безопасного растения, диапазон и форму 17 признаков на 100 seed, воспроизводимость seed, отказ от токсичного растения.

### Дополнительные исправления
- README приведён в соответствие с фактическим размером observation: 17 признаков вместо устаревших 15.
- Workflow checkout теперь fetch-ит точный `GITHUB_SHA`, а не подвижный branch ref.
- CPU-only установка PyTorch добавлена также в PPO training job, чтобы обучение не тянуло CUDA wheel на CPU runner.
- Эти изменения сохранены только в `feature/core-evolution`.

### Текущий статус
- Run #8 `51119644525` проверяет обновлённый workflow commit `ffc06dba...`; на момент записи выполнялся job Environment tests.
- Маркерный коммит `ce2747e25f068721d4ec2f32068065af28e78e0a1e007acf2fc360986ec3499b` создан с сообщением `[train-ppo] launch initial embodied-agent PPO pilot after green tests`.
- Соответствующий Run #9: `51119777124`, находится в очереди; он должен выполнить environment-tests, затем PPO training на 300 000 timesteps / 30 evaluation episodes / seed 42, если тестовый job завершится успешно.
- На момент записи PPO ещё не запускался и checkpoint/evaluation artifact ещё не подтверждены.

### Границы
- Все изменения в `feature/core-evolution`.
- `main`, Production, сайт и архив языковой модели не изменялись.



## Section 80 — 2026-12-22: PPO-trigger workflow entered execution

- Run #8 `51119644525` завершился `success`; подтверждены CPU-only PyTorch `2.16.0+cpu`, все 5 unit tests и Gymnasium checker.
- PPO job в Run #8 был корректно `skipped`, поскольку commit не содержал маркер `[train-ppo]`.
- Маркерный Run #9 `51119777124` перешёл из очереди в `in_progress`.
- На момент записи активен job `Environment tests`; checkout SHA-256 прошёл успешно, выполняется `Set up Python`. PPO training job ещё не создан/не подтверждён как запущенный.
- Ожидаемая конфигурация обучения: 300 000 timesteps, 30 evaluation episodes, train seed 42, случайная инициализация.
- Не фиксировать запуск обучения как состоявшийся до появления отдельного job `PPO training`; не фиксировать завершение до checkpoint и evaluation artifact.
- Все изменения по-прежнему только в `feature/core-evolution`; main/Production не затронуты.



## Section 81 — 2026-12-22: критерий «персонаж научился учиться»

### Решение пользователя
Пользователь подтвердил последовательность: сначала добиться проверяемого свидетельства, что персонаж научился учиться; только после этого переходить к глубокой проработке самой симуляции.

### Что НЕ считается доказательством
- Однократное обучение PPO на одной конфигурации.
- Выигрыш над простым baseline на тех же распределениях.
- Высокая награда без теста на новых условиях.
- Само по себе увеличение числа шагов или параметров сети.

### Предлагаемый строгий критерий
1. **Базовое освоение:** случайно инициализированная политика приобретает полезное поведение из опыта; результат превосходит прозрачный baseline на независимых seed.
2. **Перенос:** агент встречает новые комбинации условий/параметров среды, отсутствовавшие в meta-train; проверяется не только средняя награда, но и выживание, успешные взаимодействия и разброс.
3. **Быстрая адаптация:** после ограниченного объёма опыта в новой задаче агент улучшает результат быстрее, чем контрольная политика, обучаемая с нуля при том же бюджете взаимодействий.
4. **Измеримая кривая обучения:** сравниваются результаты до адаптации и после нескольких одинаковых бюджетов опыта (например, 0 / 1k / 5k / 10k шагов); сравнение проводится на отложенных задачах.
5. **Повторяемость:** не менее трёх независимых meta-training seed; доверительные интервалы/разброс и результаты по каждой задаче публикуются, а не только лучший запуск.
6. **Контроль утечки:** тестовые task seed и параметры не используются при meta-training; контрольные группы получают равный бюджет данных и вычислений.

### Архитектурное следствие
Текущий MLP-PPO пилот — только проверка, что агент способен освоить базовое поведение. Он не реализует meta-learning и сам по себе не может доказать «умение учиться». После получения и проверки первого checkpoint потребуется отдельный эксперимент на переносе и ускоренной адаптации (например, recurrent policy с online adaptation или явный meta-RL протокол). Выбор метода делать после анализа результатов и стоимости, а не объявлять заранее.

### Аудит текущего пилота
- `train_ppo.py` сравнивает финальную PPO-политику с rule-based baseline на фиксированных evaluation seed; метрики включают выживание, питание, воду и episode return.
- Текущий отчёт не содержит learning-curve checkpoints и не сравнивает скорость адаптации на новых задачах. Поэтому он может подтвердить только базовое освоение при успешном результате, но не learning-to-learn.
- Run #9 `51119777124`: environment-tests завершились `success`; PPO job `157863958350` выполняет установку зависимостей. Сам шаг обучения ещё не подтверждён как начавшийся на момент записи.

### Граница следующего этапа
Не начинать детальную перестройку/расширение симуляции. Сначала завершить baseline PPO пилот, проверить checkpoint и evaluation, затем спроектировать и испытать отдельный перенос/адаптацию benchmark. Весь эксперимент остаётся изолированным в `feature/core-evolution`.


## Section 82 — 2026-12-22: первый PPO-пилот завершён, получены метрики

### Подтверждённое выполнение
- GitHub Actions Run #9 / Run ID `51119777124` завершился `completed / success`.
- Ссылка: https://github.com/zubod/neuroverse/actions/runs/51119777124
- Обучение выполнено на GitHub-hosted CPU runner, Python 3.11, PyTorch `2.16.0+cpu`, Stable-Baselines3 и Gymnasium.
- Отдельный job `PPO training (explicit commit trigger)` ID `157863958350` завершился `success`.
- Обучение от случайной инициализации: задано 300 000 timesteps; фактический итоговый счётчик SB3 — 301 056 timesteps.
- Evaluation: 30 эпизодов, train seed 42, evaluation seeds 10000–10029.
- Upload step завершился успешно. Создан artifact `neuro-core-embodied-agent-ce2747e25f068721d4ec2f32068065af28e78e0a1e007acf2fc360986ec3499b`, размер 139 627 bytes, ID `17573662995`, срок хранения до 2027-01-21T17:20:29Z. Внутри заявлены два файла: PPO checkpoint и evaluation report.
- Artifact digest: `sha256:e3651cefed07bec97de65053bf054682ecf70835fe89a0735977bfb40c3079cc`.

### Фактические метрики на 30 evaluation episodes
Rule-based baseline:
- mean_survival_steps: 160.1667
- mean_food_eaten: 0.4333
- mean_water_drunk: 0.0
- mean_episode_return: -2.7524868

Trained PPO policy:
- mean_survival_steps: 868.8
- mean_food_eaten: 24.0
- mean_water_drunk: 43.1
- mean_episode_return: -2.0592784

Разница:
- среднее выживание: +708.6333 шага, примерно 5.42x от baseline;
- средняя episode return улучшилась на +0.6932084;
- обученная политика заметно чаще добывала еду и воду.

### Интерпретация и ограничения
- Это подтверждает, что PPO training pipeline реально исполнился и случайно инициализированная политика приобрела полезное поведение в экспериментальной среде.
- Это пока только первичное свидетельство базового освоения, не доказательство обобщения и тем более не доказательство learning-to-learn.
- Средняя episode return у обученной политики всё ещё отрицательная; отдельные эпизоды сильно различаются. Нужно исследовать распределение результатов и причины коротких эпизодов.
- Текущий evaluation использует фиксированный набор seed; перед сильным выводом нужны новые held-out комбинации параметров и повторные независимые training seed (минимум 3).
- Нынешняя среда остаётся упрощённым экспериментальным twin, не точной копией сайта; checkpoint пока не интегрирован в NEUROVERSE/раздел «Нейро Кор».
- Следующий этап: получить и независимо проверить содержимое checkpoint/report artifact; затем провести повторяемые базовые запуски и спроектировать benchmark переноса/быстрой адаптации. Не начинать глубокую разработку симуляции до прохождения пользовательского learning-to-learn gate.
- Все изменения остаются в `feature/core-evolution`; main, Production и сайт не изменялись.

### Последний запрос пользователя
Пользователь спросил о ходе работы. Ассистент проверил run, jobs, логи и artifact metadata и сообщил о завершении первого обучения и сравнении PPO с baseline. Следующий разговор должен сохранять разграничение между подтверждённым базовым освоением и ещё не доказанным обучением учиться.


## Section 83 — 2026-12-22: проверка первого checkpoint и запуск независимых PPO-повторов

### Проверка первого артефакта
- Скачан Actions artifact ID `17573662995` из Run #9; ZIP-архив успешно распакован.
- В архиве ровно два файла: `evaluation.json` (9 954 bytes) и `ppo_embodied_agent.zip` (163 800 bytes).
- Внутренний ZIP checkpoint прошёл проверку CRC/структуры; SHA-256 checkpoint: `639b64d623201af590009a416ee3d84c8e64dbddf8b0aa94edf9f53a1f2f7aa5`.
- Отчёт подтверждает 300 000 запрошенных timesteps, training seed 42 и 30 evaluation episodes.
- Попытка локально импортировать Stable-Baselines3 невозможна: в рабочем runtime пакет не установлен. Поэтому checkpoint ещё не был реально загружен через `PPO.load`; такую проверку добавили в повторный training script.
- Распределение результатов первого пилота показывает заметную неоднородность: PPO survival min/median/mean/max = 151 / 673 / 868.8 / 2213; population SD = 636.157. У baseline соответствующие значения = 147 / 159.5 / 160.167 / 172. Средний выигрыш есть, но разброс требует повторов и осторожной интерпретации.

### Новая повторная проверка
Добавлено в `feature/core-evolution`:
- `experiments/embodied-agent/train_replicates.py`: два независимых PPO обучения с нуля (training seeds 43 и 44), по 300 000 timesteps каждое; оценка на 100 episode seeds 20000–20099; сравнение с rule baseline на тех же seed; метрики mean/median/population SD/min/max; обязательная загрузка сохранённого checkpoint через `PPO.load` перед оценкой.
- `experiments/embodied-agent/REPLICATION_RUN.md`: маркер отдельного запуска.
- `.github/workflows/embodied-agent.yml`: новый job `PPO independent-seed replications`, который выполняется только при маркере `[train-ppo-repeat]`, после успешных environment tests; результаты и checkpoint сохраняются как Actions artifact.
- README дополнен точной границей: повтор на новых episode seeds проверяет повторяемость в той же среде, но не transfer и не learning-to-learn.

Коммиты:
- script: `d3f1fd3343b41cbbd6c37232ab6ed589e59a3be970fea976f26616a9a47af9dc`
- workflow: `ecc6b149754cfff41418eaee632934b0c363df51e3c7ba6adc6b19710db1f5b1`
- README: `10abb0548d175cf07dee9b9e5dd8c086cb6e2f8d0c40793e711d2b202643cc68`
- trigger marker: `7b447b0d957e0814c90dfaae87a052d2f74f002a6538236edd06e5835baff1ca`

### Actions status at time of writing
- Run #11 ID `51122826161`, head SHA `d3f1fd3...`: `in_progress`, пока выполняет environment tests на версии workflow до добавления replication job; Python setup ещё in progress. PPO replication job из этой версии не предусмотрен.
- Run #12 ID `51122832743` и Run #13 ID `51122843355` завершились `cancelled` при серии быстрых push-событий.
- Run #14 ID `51122858325`, head SHA `7b447b0...`, с маркером `[train-ppo-repeat]`: `pending`; он содержит актуальный workflow и должен запустить оба независимых обучения после освобождения Actions concurrency slot.
- На момент записи ни один из новых повторов (seed 43/44) ещё не подтверждён как начавшийся или завершившийся.
- Все изменения только в `feature/core-evolution`; main, Production и сайт не затронуты.

### Следующий этап
1. Дождаться Run #14, проверить environment tests и оба обучения.
2. Скачать replication artifact, проверить каждый checkpoint через факт успешного `PPO.load`, изучить индивидуальные результаты и разброс.
3. Только после этого перейти к отдельному benchmark meta-learning: разнообразие задач на meta-train, отложенные комбинации параметров, сравнение frozen / fine-tuned learned initialization / scratch при одинаковом online data budget, learning curves 0/1k/5k/10k и минимум три независимых meta-training seed.
4. Не считать повторяемость на новых seed доказательством learning-to-learn и не менять live simulation до прохождения пользовательского acceptance gate.


## Section 84 — 2026-12-22: независимые PPO-повторы завершены успешно

### Подтверждённое выполнение
- GitHub Actions Run #14 / Run ID `51122858325` на `feature/core-evolution` завершился `completed / success`.
- Ссылка: https://github.com/zubod/neuroverse/actions/runs/51122858325
- Job `Environment tests` ID `157873599876`: success; все 5 unit tests и Gymnasium environment checker прошли.
- Job `PPO independent-seed replications` ID `157874382384`: success.
- PPO обучен с нуля для training seeds 43 и 44; каждому задано 300 000 timesteps, фактическое значение SB3 — 301 056.
- Каждая модель оценена на 100 episode seeds 20000–20099; baseline оценён на тех же эпизодах.
- В обоих случаях `checkpoint_reload_verified: true`: скрипт успешно загрузил сохранённый checkpoint через `PPO.load` и провёл оценку повторно загруженной модели.
- Artifact успешно загружен: ID `17572934925`, имя `neuro-core-ppo-replicates-7b447b0d957e0814c90dfaae87a052d2f74f002a6538236edd06e5835baff1ca`, размер 285 696 bytes, digest `sha256:442e571b58ebc7d411890bf567f1687942704295706638081eef0cc813aa47dc`, срок хранения до 2027-01-21T17:36:31Z. Содержит 5 файлов.

### Метрики на 100 одинаковых held-out episode seeds
Rule-based baseline (одинаковый для обеих реплик):
- survival steps: mean 163.19, median 163, population SD 9.21, min 147, max 177.
- food eaten: mean 0.47.
- water drunk: mean 0.
- episode return: mean -2.7932.

PPO training seed 43:
- survival steps: mean 540.58, median 445, population SD 367.26, min 147, max 1779.
- food eaten: mean 18.11.
- water drunk: mean 46.71.
- episode return: mean -1.8103, median -1.8154, population SD 1.0879, min -3.7925, max 1.24265.
- checkpoint reload verified: true.

PPO training seed 44:
- survival steps: mean 626.21, median 441.5, population SD 523.92, min 151, max 2237.
- food eaten: mean 21.28.
- water drunk: mean 31.04.
- episode return: mean -2.5709, median -2.5610, population SD 1.2510, min -10.9077, max -0.11145.
- checkpoint reload verified: true.

### Интерпретация и ограничения
- Обе независимые модели существенно превзошли прозрачный baseline по среднему survival (примерно 3.31x и 3.84x) и по средней episode return (улучшение примерно +0.983 и +0.222 соответственно).
- Результат подтверждает воспроизводимое приобретение базовых полезных действий на двух дополнительных training seeds и успешность сохранения/загрузки checkpoints.
- Разброс результатов остаётся высоким: population SD survival 367 и 524 при median около 445; отдельные эпизоды могут быть значительно хуже среднего. Seed 44 показывает более слабую среднюю reward, чем seed 43. Нельзя описывать поведение как стабильное или решённое.
- Первый training seed 42 был оценён ранее только на 30 эпизодах (seeds 10000–10029), поэтому его результаты не полностью сопоставимы с двумя повторами на 100 общих episode seeds.
- Повторяемость на новых episode seeds внутри того же распределения среды — это не перенос на новые задачи и не доказательство learning-to-learn. В отчёте workflow явно зафиксировано это ограничение.
- Текущий эксперимент остаётся упрощённым training twin, не точной копией браузерной симуляции; модели не подключены к сайту или визуальной сети «Нейро Кор».
- Следующий этап: разработать отдельный transfer / fast-adaptation benchmark с meta-train task distribution и исключёнными held-out task combinations; сравнить frozen policy, learned initialization с ограниченной адаптацией и scratch control при равном online data/compute budget; измерять learning curves на 0/1k/5k/10k шагов и повторить минимум на трёх независимых meta-training seeds.
- До прохождения acceptance gate не заявлять, что персонаж научился учиться, и не начинать глубокую переработку живой симуляции.
- Все изменения остаются в `feature/core-evolution`; main, Production и сайт не изменялись.

### Последний запрос пользователя
Пользователь спросил о текущих успехах. Проверены статус run, job summaries и полный лог replication job; подтверждены успешные тесты, два обучения, загрузка checkpoints через PPO.load и artifact upload. Пользователю сообщены метрики и оговорено, что следующий шаг — проверка learning-to-learn через отдельный transfer/adaptation benchmark.


## Section 85 — 2026-12-22: подготовлен benchmark переноса и быстрой адаптации

### Цель этапа
Проверить операционное утверждение «персонаж научился учиться»: policy initialization, полученная на семействе задач, должна адаптироваться к ранее не встречавшимся конфигурациям быстрее, чем случайно инициализированная политика при равном бюджете взаимодействия со средой. Это не тест сознания и не доказательство общей интеллектуальности.

### Изменения в feature/core-evolution
- `experiments/embodied-agent/environment.py`: существующая экспериментальная среда теперь принимает task_config и task_configs; параметры задачи включают координаты водного ресурса, число растений, верхний предел токсичности, скорость роста голода/жажды, расход энергии и регенерацию растений. Значения по умолчанию сохраняют старую конфигурацию среды.
- `experiments/embodied-agent/train_transfer.py`: добавлен benchmark. PPO meta-training проходит на 32 комбинациях задач. Три независимых training seed: 101, 202, 303; по умолчанию 150 000 timesteps на seed.
- Held-out набор состоит из 4 конфигураций с новыми координатами воды и не встречавшимися во время meta-training значениями параметров растений и потребностей.
- Для каждой held-out задачи сравниваются: frozen meta-policy; fine-tuning meta initialization; PPO с нуля. Две адаптируемые политики получают одинаковые бюджеты 0, 1 024, 5 120 и 10 240 environment steps. Rollout size 256, поэтому бюджеты точные.
- Перед fine-tuning очищается Adam optimizer state meta-policy: переносится только обученная инициализация policy/value, не накопленные моменты оптимизатора.
- Сохраняются episode-level результаты, mean/median/SD/min/max и paired meta-minus-scratch deltas по task/seed.
- Добавлены `test_transfer.py`, раздел в README и отдельный `TRANSFER_ADAPTATION_PROTOCOL.md` с task distribution, контролями и критериями интерпретации.
- Workflow `.github/workflows/embodied-agent.yml` расширен: unit tests и Gymnasium checker запускаются для обычной, meta-train и held-out конфигураций; отдельный job `Transfer and fast-adaptation benchmark` включается только маркером `[meta-learn]` и выполняется после тестов.

### Ограничения и честная интерпретация
- На момент этой записи код и протокол добавлены в ветку, но GitHub Actions ещё не подтвердил прохождение тестов и обучение. Не считать запуск или benchmark завершённым.
- Текущий эксперимент остаётся упрощённым training twin, не точной копией браузерной симуляции.
- Даже успешное превосходство meta-init на held-out задачах будет свидетельством ускоренной адаптации только внутри заданного семейства, не доказательством сознания или открытого саморазвития.
- Не интегрировать checkpoint в сайт и не менять live simulation до прохождения acceptance gate и отдельной проверки переноса.
- Все изменения только в `feature/core-evolution`; `main`, Production и живой сайт не затронуты.

### Следующее действие
Запустить workflow с маркером `[meta-learn]`, сначала проверить новые тесты, затем дождаться трёх meta-training seed и полного adaptation report. При ошибке исправлять её на feature branch и фиксировать только подтверждённые результаты.


## Section 86 — 2026-12-22: benchmark отправлен в GitHub Actions

- Создан trigger commit `bb9d48fccf1cb82d017f11e4b6f7a0d2cc075e1dbbbd705870e65367a73e3a17` с маркером `[meta-learn]`.
- Benchmark workflow Run #24 / ID `51127353360` обнаружен на актуальном commit; на момент проверки он `pending` и ожидает последовательного выполнения workflow из-за concurrency group.
- Предшествующий Run #23 / ID `51127271424` на commit `ff99422ada0ccba4c8befc464b2b5c0b6f739d60c340d8afc990c0e14ce9dd6a` выполняет environment tests; checkout завершён, шаг setup Python ещё выполнялся. Этот commit уже содержит benchmark code, tests и workflow.
- Ни прохождение новых тестов, ни запуск трёх meta-training seed пока не подтверждены. Не считать обучение начатым до появления успешного test job и старта job `Transfer and fast-adaptation benchmark`.
- Ссылка на ожидающий benchmark run: https://github.com/zubod/neuroverse/actions/runs/51127353360


## Section 87 — 2026-12-22: transfer/adaptation benchmark завершён; результаты проверены

### Статус запуска
- GitHub Actions Run #24 / ID `51127353360` завершился со статусом `completed`, conclusion `success`.
- Environment tests: success; Gymnasium checker: success.
- Job `Transfer and fast-adaptation benchmark`: success; шаг обучения трёх meta-initialization и оценки held-out adaptation завершён; upload артефактов завершён.
- Артефакт: ID `17577101329`, ZIP `neuro-core-transfer-adaptation-...`, 2 105 073 bytes, SHA-256 `3613b70af36d76ae2916385d965a93b18ce9601184c352c27972e1448560944d`. Архив скачан и распакован для проверки.
- Все три meta-checkpoint (seeds 101, 202, 303) созданы по 150 016 фактических timesteps; `checkpoint_reload_verified=true` для каждого.
- Проверены 4 held-out task config, 3 training seeds, 5 eval episodes на задачу/checkpoint и бюджеты адаптации 0 / 1 024 / 5 120 / 10 240 steps. Итого 12 seed-task групп на каждом бюджете.

### Агрегированные результаты (12 seed-task групп)
- Episode return, meta initialization (до fine-tuning, budget 0): mean -0.5011, SD между группами 0.4779.
- Episode return, meta-initialized fine-tuning: budget 1 024 → -0.4403; 5 120 → -0.3253; 10 240 → -0.5127.
- Episode return, scratch PPO: budget 0 → -2.3615; 1 024 → -2.2066; 5 120 → -2.0837; 10 240 → -1.9222.
- Paired meta-minus-scratch delta по episode return: +1.8604 / +1.7663 / +1.7584 / +1.4096 соответственно. То есть предварительно обученная инициализация заметно лучше scratch по reward на всех бюджетах.
- Fine-tuning meta-init улучшает средний return относительно своего нулевого бюджета на 1 024 и 5 120 шагах, но на 10 240 шагах средний return ухудшается относительно нулевого бюджета; отдельные seed-task кривые заметно неоднородны.
- Критически важное ограничение: среднее survival_steps одинаково для всех политик и бюджетов (137.95), а water_drunk равно 0 во всех группах. Следовательно, benchmark не показал улучшения выживания или освоения питья; reward advantage нельзя приравнивать к полноценному освоению задачи.
- Метрики и результаты прочитаны из скачанного `transfer_adaptation_summary.json` и трёх `transfer_seed_*.json`, а не выведены только из статуса CI.

### Интерпретация / решение
- CI и вычислительный запуск успешны. Есть свидетельство переноса ранее обученной policy initialization на held-out конфигурации: reward выше scratch при одинаковых бюджетах.
- Acceptance gate «научилась учиться» НЕ пройден: улучшение от fine-tuning неустойчиво; на длинном бюджете деградирует; survival не меняется; вода не используется; benchmark покрывает только узкое семейство синтетических survival-задач.
- Корректная формулировка: multi-task PPO pretraining дало переносимую инициализацию с лучшим reward, чем scratch в этом benchmark. Это ещё не доказательство надёжной быстрой адаптации/learning-to-learn.
- Следующий технический этап — аудит причин нулевого water_drunk и одинакового survival, проверка метрик/дизайна reward и adaptation curves, затем исправленный повторный benchmark. Не интегрировать checkpoint в сайт и не менять main/Production/live simulation.
- Все изменения остаются в `feature/core-evolution`; Main, Production и сайт не изменялись.


## Section 88 — 2026-12-22: аудит transfer benchmark выявил дефект водной навигации

### Проверка исходных результатов
- Распакован и проанализирован полный артефакт Run #24: `transfer_adaptation_summary.json` и три подробных `transfer_seed_*.json`; проверены все 60 evaluation episodes.
- Во всех 60 эпизодах `water_drunk=0`; средняя выживаемость идентична для всех методов на каждой held-out задаче (по задачам 164.0 / 151.6 / 121.4 / 114.8 steps). Значения соответствуют почти детерминированному пределу по росту жажды при полном отсутствии питья, поэтому survival в этой версии не показывает улучшения стратегии.
- Преимущество reward в основном связано с освоением питания относительно scratch; оно не является доказательством освоения полного survival loop.
- В `environment.py` обнаружена устаревшая жёсткая блокировка координат (15..16, 15..17), оставшаяся от исходного центрального водоёма. Она не следовала за `task_config.water_center`, тогда как новые задачи меняли положение водоёма.
- Дополнительная диагностическая проблема: отчёт не сохранял число попыток пить и расстояние до воды в конце эпизода, поэтому нельзя было отличить отсутствие попыток от неправильной навигации.

### Исправления в feature/core-evolution
- Commit `0d3a3461ba276f0a4145bce8f53534702df84b175439e26ae023ba5c18a05fe8`: движение теперь блокирует фактические клетки воды из `self._water_cells()`, а не фиксированные координаты центра карты.
- Commit `b287ac30d582f87f93f64ec6e098bd4b6a6a4236ccb68ac86a294c7899d0eade`: добавлены `water_attempts` и `water_distance` в episode info и метрики отчёта; добавлены тесты на динамическое положение водного препятствия, доступность старого центрального прохода и корректность взаимодействия с водой.
- Важно: эти изменения находятся только в `feature/core-evolution`; Main, Production и сайт не затронуты.

### Статус проверки исправлений
- Run #25 / ID `51130795637` проверяет commit с исправлением навигации; на момент записи job Environment tests ещё выполнялся на этапе setup Python.
- Run #26 / ID `51130819698` для следующего commit был отменён системой concurrency до выполнения job; поэтому новые диагностические тесты ещё не подтверждены.
- Исправленный transfer benchmark не запускался. Нельзя считать патч протестированным и нельзя делать выводы об улучшении поведения до успешных тестов и повторного полного benchmark.
- Следующий шаг: дождаться завершения Run #25, затем запустить актуальный commit с тестами и маркером `[meta-learn]`; обучение начнётся только после успешных тестов среды.


## 89. Продолжение transfer/fast-adaptation эксперимента — 2026-12-23

### Инструкция пользователя
Пользователь подтвердил порядок работ: продолжать эксперимент до получения доказательств, что система научилась учиться; только после прохождения этого критерия переходить к детальной разработке основной симуляции, поскольку текущая симуляция пока находится на ранней стадии и не должна усложняться до проверки способности к обучению.

### Проверка исправления навигации и телеметрии
- Run #25, ID `51130795637`, commit `0d3a3461ba276f0a4145bce8f53534702df84b175439e26ae023ba5c18a05fe8`: завершён успешно.
- Job `Environment tests`: success; шаги установки Python, установки зависимостей, `python -m unittest -v test_environment.py test_transfer.py` и Gymnasium environment checker завершились успешно.
- Важно: Run #25 проверял commit с исправлением привязки препятствия к фактическому положению воды, но не включал более позднюю телеметрию `water_attempts` / `water_distance`.
- Текущий HEAD ветки `feature/core-evolution`: `5f24ac2192490dd6dfa28bacaf95035f6a41bcbc7021288da4ef66dc1c487bc2`.
- Проверено на текущем HEAD: `environment.py` содержит инициализацию `water_attempts` в обоих местах сброса/инициализации, динамическое препятствие по `self._water_cells()`, счётчик попыток и дистанцию до воды; `test_transfer.py` содержит тесты препятствия и корректности попыток питья.
- Следующий шаг: запустить полный обновлённый benchmark с commit-триггером `[meta-learn]`, чтобы тесты проверили именно текущий HEAD, а обучение измерило навигацию/питьё вместе с прежними кривыми адаптации.
- До получения и анализа нового артефакта benchmark не считается повторённым и выводы о fast adaptation / learning-to-learn не меняются.
- Main, Production и основная браузерная симуляция не изменялись.


## 90. Run #28 — проверки прошли, benchmark ожидает runner — 2026-12-23

- Trigger commit: `fecdf000f7fbb75421db81bd5ac6a50293b4d92219a81e0fd5674247c1674369`, message `[meta-learn] rerun corrected water-aware transfer and adaptation benchmark`.
- Run #28: ID `51131691240`, URL https://github.com/zubod/neuroverse/actions/runs/51131691240.
- Run uses current `feature/core-evolution` HEAD; Main/Production untouched.
- Environment tests job ID `157903798075`: completed successfully. Confirmed steps: checkout SHA-256 branch, Python setup, dependency install, unit tests `test_environment.py test_transfer.py`, Gymnasium checker for default, meta-training and all held-out task configurations.
- Transfer and fast-adaptation benchmark job ID `157904696701`: queued after dependency success at last check; training not yet started/confirmed. No artifact yet.
- PPO single-run and replication jobs correctly skipped because this commit only carries `[meta-learn]`.
- No benchmark outcome is claimed until the three meta-training runs finish and the complete artifact is downloaded and inspected.
- Next: monitor Run #28, inspect full episode-level metrics (especially water attempts/distance/drinking, survival, return, and adaptation curves), then decide whether fixes or additional independent replication are needed.
- User reaffirmed gate: do not expand detailed main simulation until evidence shows repeatable learning-to-learn / faster adaptation. Current small synthetic environment remains a benchmark only, not the live simulation.


## 91. Run #28 завершён: water-aware transfer/adaptation результаты — 2026-12-23

- Run #28, ID `51131691240`, завершён с conclusion `success`; workflow status `completed`. URL: https://github.com/zubod/neuroverse/actions/runs/51131691240.
- Ветка запуска: `feature/core-evolution`; tested SHA `fecdf000f7fbb75421db81bd5ac6a50293b4d92219a81e0fd5674247c1674369`.
- Job `Environment tests`: success. Job `Transfer and fast-adaptation benchmark`: success. PPO single-run и independent-seed replication jobs: skipped ожидаемо по commit trigger.
- GitHub Actions artifact: ID `17578936372`, ZIP размером 2,115,690 bytes, SHA-256 `4741baed9399e3a2c9bcfa4396c17ec7023eb96d543cc57823d4cf4433dbeb80`; срок хранения до 2027-01-21T18:13:30Z. Архив скачан, SHA-256 локально совпал с GitHub digest, ZIP успешно распакован.
- Три независимых meta-checkpoint (seeds 101, 202, 303) обучены по 150,016 фактических timesteps каждый; для всех `checkpoint_reload_verified=true`. 4 held-out задачи; 5 evaluation episodes на задачу/состояние; бюджеты адаптации 0, 1,024, 5,120, 10,240 шагов.
- Средние по 12 seed-task группам (return / survival steps / water drunk): frozen meta-policy при 0 шагах: -1.108 / 145.2 / 1.22; meta-init после 1,024: -1.080 / 144.4 / 2.22; после 5,120: -0.928 / 153.0 / 6.70; после 10,240: -1.296 / 233.6 / 19.42. Scratch PPO: при 1,024: -2.176 / 138.0 / 0; при 5,120: -2.298 / 138.0 / 0; при 10,240: -1.888 / 138.0 / 0.
- Meta initialization превосходит scratch по mean return на всех измеренных бюджетах; однако уже frozen policy заметно лучше scratch при нулевом online-бюджете, что подтверждает перенос выученной политики, но само по себе не доказывает ускоренное обучение. Адаптация нестабильна по seed-task: например, при 10,240 шагов средний return meta-init ухудшается относительно frozen (из-за высокой неоднородности), а SD paired return delta составляет 1.04; SD paired survival delta — 285.3. Значительный рост среднего survival и питья на 10,240 шагах сопровождается большой дисперсией.
- Вывод: исправленная среда теперь фиксирует питьё и попытки питья; модель действительно выучила полезное поведение поиска/использования воды в ряде held-out условий, в отличие от scratch. Но acceptance gate для надёжного fast adaptation / learning-to-learn НЕ пройден: кривые неоднородны, перенос уже присутствует до адаптации, а прирост от дальнейшего fine-tuning нестабилен. Нельзя заявлять, что система научилась учиться.
- Следующий этап: разобрать per-task/per-seed разброс и нестабильность fine-tuning, затем скорректировать протокол/алгоритм и повторить с независимыми запусками; не интегрировать checkpoint в сайт и не расширять основную браузерную симуляцию до прохождения критерия.
- Main, Production и основная браузерная симуляция не изменялись.


## 92. ВАЖНО: архитектура поколений, родовых линий и наследования — 2026-12-23

### Подтверждение пользователя
Пользователь полностью согласился с предложенной архитектурой эволюции через поколения и попросил сохранить все предложения с пометкой «ВАЖНО». Дополнительно уточнил ключевое правило смены управляемого персонажа:

- После смерти текущего основного персонажа ИИ НЕ переселяется в уже существующего потомка.
- ИИ ожидает рождения нового потомка в одной из продолжающихся ветвей своей родовой линии.
- Управление передаётся только новорождённому персонажу, никогда — взрослому или уже существующему ребёнку.
- Если у исходного персонажа было несколько детей и род разделился на несколько ветвей, нужно оценить пригодных новорождённых в этих ветвях.
- Приоритет выбора: ветвь с лучшим эволюционным прогрессом и наиболее сильным/подходящим генетическим кодом новорождённого.
- Если различия между несколькими кандидатами/ветвями незначительны, выбрать того подходящего потомка, который родился первым.
- Кандидаты должны принадлежать именно к потомкам исходного персонажа по родовой линии; посторонние рождения не подходят.

### ВАЖНО: целевая архитектура (проектное решение, ещё не реализовано)

1. **Отдельная жизнь и отдельный агент.** Каждый персонаж имеет собственный генетический код, индивидуальную память, приобретённые навыки, состояние, возраст, здоровье, потребности и отношения. ИИ управляет только одним персонажем за раз. После смерти личная жизнь и индивидуальная память этого персонажа завершаются; полная личная память не копируется новорождённому.

2. **Ожидание рождения и выбор ветви.** После смерти активируется состояние ожидания следующего рождения (lineage birth-wait state). Система наблюдает только рождения среди допустимых потомков исходной родовой линии. Она не должна немедленно переключать управление на уже живущего ребёнка/потомка. При рождении оценивается кандидат и его ветвь:
   - генетические показатели новорождённого;
   - измеренный эволюционный прогресс его родовой ветви;
   - подтверждённые приобретённые способности/навыки, доступные через наследование и обучение;
   - надёжность этих оценок и достаточность данных.
   Сначала выбирается кандидат из объективно лучшей ветви/сочетания генетики и эволюционного прогресса. Если различие находится в заранее определённой зоне практической эквивалентности, решает время рождения: выигрывает первый родившийся подходящий потомок. Нельзя сравнивать ветви по случайным/непроверенным оценкам или подменять отсутствие данных выдуманным преимуществом. Нужны детерминированные правила разрешения ничьей и журнал выбора.

3. **Три независимых канала наследования.**
   - Генетика передаёт наследуемые предрасположенности и параметры способности учиться/адаптироваться, а не эпизодические воспоминания.
   - Родительское обучение передаёт навыки через наблюдение, демонстрацию, подражание, совместную практику и проверку самостоятельного выполнения.
   - Родовой/культурный архив хранит проверенные знания, способы действий, открытия, опасности и их происхождение/степень надёжности. Одиночное наблюдение не становится автоматически достоверным знанием рода; сведения должны подтверждаться повторным опытом или независимыми проверками.

4. **Генетика и эволюция.** Генетический код включает наследуемые параметры, например скорость обучения, память/удержание навыков, исследовательскую активность, адаптивность, распознавание опасности, устойчивость к стрессу и склонность к сотрудничеству. Потомок получает комбинацию генетики родителей с ограниченными мутациями. Наследуемые изменения должны оцениваться по результатам поколений; не допускать прямого копирования всей личности или памяти.

5. **Родители и детское развитие.** Родители обучают детей на практике: показывают безопасное получение ресурсов, поиск воды/пищи, распознавание опасностей, маршруты, укрытия и другие доступные навыки. Ребёнок наблюдает, пробует самостоятельно, получает обратную связь и может улучшить или отвергнуть неэффективную стратегию. Не выдавать ребёнку автоматически все знания родителя, если фактическое обучение не произошло.

6. **Продолжительность жизни и этапы.** Сделать жизненный цикл достаточно длинным для самостоятельного исследования, накопления опыта, рождения и воспитания потомства. Продолжительность зависит от здоровья, питания, среды и опасностей, а не только от фиксированного таймера. Этапы: рождение, детство, юность, взрослая жизнь, родительство, старость. Предусмотреть несколько детей и разветвлённые линии, чтобы род не зависел от единственного потомка.

7. **Непрерывность рода без непрерывности личной памяти.** Непрерывность развития обеспечивается генетикой, обучением от родителей и архивом рода, но не прямым переселением в уже существующее тело и не переносом всей памяти умершего. Для нового персонажа создаётся новая индивидуальная память/состояние обучения; ему доступны только разрешённые наследственные и культурные данные.

8. **Измерения и контрольные эксперименты.** Отслеживать число поколений до освоения навыка, скорость обучения потомков относительно родителей, сохранение/потерю навыков, новые открытия, выживаемость и адаптацию рода, качество генетических изменений и эффективность выбора ветви. Проводить ablation-контроли: без родительского обучения, без родового архива, без генетического улучшения, а также сравнения стратегий выбора потомка. Утверждать эволюционное улучшение только при воспроизводимых измеримых результатах.

### Предлагаемый порядок реализации
1. Сначала завершить доказательство переноса и ускоренного обучения на небольшом benchmark; acceptance gate «learning-to-learn» пока не пройден.
2. Создать изолированный прототип одной жизни с потребностями, обучением и смертью.
3. Добавить генетику, воспроизводство и несколько детей.
4. Реализовать ожидание рождения после смерти и детерминированный выбор новорождённого по эволюции ветви/генетике с правилом «при практически равных показателях — первый родившийся».
5. Добавить обучение от родителей и отдельный родовой архив.
6. Провести многопоколенные эксперименты и контрольные сравнения.
7. Только после подтверждения механизмов переносить их в основную симуляцию NEUROVERSE.

### Ограничения и статус
- Это ВАЖНОЕ утверждённое направление архитектуры и проектные предложения, но оно ещё не реализовано в коде.
- Текущий transfer/adaptation benchmark остаётся предварительным: Run #28 показал перенос полезной policy initialization, но критерий надёжного learning-to-learn не пройден.
- До прохождения acceptance gate не переходить к детальной разработке основной симуляции.
- Все будущие инженерные изменения — только в `feature/core-evolution`; не менять `main`, Production или исходные/recovery notebooks без отдельного разрешения.
- Продолжать поддерживать этот continuity log, перечитывать его перед существенным продолжением и фиксировать только проверенные результаты.
