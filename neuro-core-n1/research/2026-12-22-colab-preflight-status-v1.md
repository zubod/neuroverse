# NEURO CORE — Colab SFT Preflight Status v1

Date: 2026-12-22  
Status: **static preparation complete; ready to begin Colab runtime preflight**  
Training status: not started. No model weights have been downloaded by this workflow, no checkpoint has been trained, and no Colab/GPU session has been run.

## Static preparation completed

### Source and reproducibility
- Dedicated branch: `feature/core-evolution`; notebook refuses a dirty checkout and verifies that local HEAD equals fetched remote branch HEAD.
- Git commit, tree SHA, origin URL, and clean-worktree status are captured in run context and rechecked after tests and before final manifest.
- All changes remain isolated from `main` and Production.

### Dataset and GPT expert review
- Training: 128 synthetic AI-authored/AI-reviewed examples, eight N1 tasks.
- Classification holdout: 200 cases, 25 per task, five source groups per task.
- Generation holdout: 24 cases, three per task.
- GPT-6 performed retrospective semantic expert review across all 128 training prompt/target pairs, all 200 classification holdout prompts/labels, and all 24 generation holdout prompt/target pairs.
- 22 unsupported numeric outcome targets were set to null (21 training, one generation holdout).
- Positive signal examples explicitly state permission and a fresh baseline.
- Metric alignment, abstention/risk, and verification methods were corrected where necessary.
- Provenance remains AI; this is not human attestation or blind model-output review.

### Model and training pipeline
- Base model and immutable revision pinned: `mossez-systems/Mossez-100M-Instruct`, `6cd0780140510ed618e05256fe178196d50e0ee9`.
- Tokenizer SHA-256 pinned; vocabulary, chat template, context length, tied embeddings, stop tokens, and model/tokenizer compatibility are checked before baseline generation.
- Assistant-only SFT encoding, no prompt truncation, source-group-held-out validation, deterministic seeds, validation-loss best checkpoint selection, and strict checkpoint export checks are implemented.
- AI-reviewed training is explicitly opted in for research use; release-quality claims remain disabled.

### Evaluation, review, and artifacts
- Baseline/post-SFT classification and generation evaluations use the same frozen datasets and decoding configuration.
- Reports preserve raw outputs in blind review packets.
- A paired blind GPT review packet is generated with 448 records: 400 classification and 48 generation. The separate unblind map binds phase, original case IDs, and raw-output hashes.
- Run-bundle verifier checks exact artifact inventory, hashes, dataset provenance, checkpoint package audit, offline reload, paired prompts, packet/map integrity, and quality flags.
- A checkpoint-stage Google Drive backup is created immediately after offline checkpoint reload; final artifacts are merged without overwriting and the same verifier checks the completed Drive copy.

### CI
- Latest full validation: CI #911 SUCCESS, 473 tests.
- Notebook code cells compile in tests; the source/fixture tests cover data, training/evaluation contracts, blind packet builder, run-bundle verifier, and backup workflow.

## First Colab run: runtime gates

The first Colab run is the next authorized operational stage, but it must stop at any failed gate:

1. GPU runtime exists and is visible; CPU-only execution is rejected.
2. Dependencies install successfully and the full test suite passes inside Colab.
3. The pinned Hugging Face model revision resolves exactly; tokenizer hash, vocabulary, context, embeddings, and chat template match.
4. Baseline classification and generation evaluations complete with exact dataset hashes and research-only provenance.
5. SFT completes; the validation-loss-selected checkpoint is exported and package-audited.
6. Offline checkpoint/tokenizer reload succeeds.
7. The checkpoint-stage Google Drive backup is copied and hash-verified before post-SFT evaluation.
8. Post-SFT evaluations and same-holdout comparison complete.
9. The 448-case blind packet and separate unblind map are created; full run bundle passes verifier.
10. Final Drive merge and verifier pass.

If any runtime gate fails, preserve the failure logs and the last verified stage backup; do not bypass the gate or silently continue.

## What this status does not claim

- No trained model or checkpoint exists yet.
- No actual baseline/post-SFT model scores exist.
- No actual GPT blind review of model outputs has happened; it awaits the 448-case packet from Colab.
- No measured package size, latency, RAM/VRAM usage, or mobile performance exists.
- The 200–300 MB target remains unmeasured; quantization is not part of this first SFT run.
- A successful Colab run is a research milestone, not proof of consciousness, general autonomy, production readiness, or real-world competence.

## Readiness decision

Static preparation is complete and CI is green. The project is ready to enter the **Colab runtime preflight and first research run**. Actual SFT training begins only after GPU, dependency, pinned-model, baseline, and data-provenance gates pass. This status is not a claim that training has already started or succeeded.
