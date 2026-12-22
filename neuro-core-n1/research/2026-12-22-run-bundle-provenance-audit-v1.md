# NEURO CORE — run bundle provenance and backup audit v1

Status: implementation and CI-tested; no real Colab run has been produced.

## Purpose

Bind a future SFT experiment bundle to the exact approved Git source, pinned model revision, input dataset hashes, and a complete byte-level inventory. The same verifier must validate both the local run directory and its independent Google Drive copy.

## Source provenance captured by the notebook

Before collecting data or running the experiment, the Colab notebook records:

- repository `zubod/neuroverse`;
- branch `feature/core-evolution`;
- exact Git commit and tree SHA;
- configured `origin` remote;
- a clean-worktree assertion;
- equality between checked-out HEAD and fetched `origin/feature/core-evolution`;
- pinned Mossez-100M-Instruct model ID and immutable revision.

The checkout is checked again after dependency installation, compilation, and unit tests, before source files are copied. The notebook checks commit, tree, and clean source state again before freezing the final run manifest. Generated run artifacts and bytecode caches are excluded from the clean-source check; source changes are not.

## Frozen run inventory

The run manifest lists every regular file other than the manifest itself. Each entry must have:

- one canonical POSIX relative path;
- a unique path, with case-fold collisions rejected;
- a positive byte size;
- a lowercase SHA-256 digest.

The verifier rejects traversal paths, absolute paths, backslashes, duplicate/case-colliding names, symlinks, special filesystem entries, missing files, unlisted extra files, size mismatches, hash mismatches, and an incorrect file count. Hashing is streamed in 1 MiB chunks to avoid loading model weights into RAM.

The verifier also checks that `run_context.json` and `run_manifest.json` agree on repository, branch, commit, tree, remote, model identity, dataset hashes, exact expected row counts, and AI-authored/AI-reviewed research-only provenance. The approved model ID/revision are pinned in the verifier. Each copied training/classification-eval/generation-eval dataset path must have the exact SHA-256 recorded in run context. JSON parsing rejects duplicate object keys rather than silently accepting the last value. The verifier can require an exact expected Git commit supplied by the notebook.

## Backup verification

The notebook first verifies the local run bundle. It then copies the complete run directory to a unique, non-overwriting Google Drive destination, compares the source and copied manifest hashes, and runs the same independent verifier against the Drive copy. The backup must match the source commit, file count, and total bytes.

The manifest intentionally does not hash itself. Its exact bytes are compared between local and Drive copies; all other files are covered by the manifest inventory.

## Tests

`tests/test_verify_run_bundle.py` exercises valid bundles, missing/extra files, duplicate and case-colliding paths, traversal and noncanonical paths, tampering, wrong Git commits, dirty worktrees, symlinks, self-listing manifests, invalid file counts, unapproved model revisions, and invalid dataset provenance.

`tests/test_ai_curated_notebook.py` checks that the notebook binds its run to the clean feature branch commit/tree and invokes the verifier both before and after the Drive copy.

## Limitations

- CI validates verifier logic and notebook source assertions; it does not execute Colab, mount Google Drive, train a model, or create a real run bundle.
- Git commit/tree metadata and a clean checkout establish the source revision at the notebook's capture points. The byte-level run manifest independently protects the copied run files from subsequent alteration.
- Dataset provenance remains AI-authored / AI-reviewed. This audit does not make the corpus independent or human-reviewed.
- No checkpoint size, model quality, latency, quantization result, or mobile readiness is claimed.


## Checkpoint-stage Drive backup — 2026-12-22

The Colab notebook now creates a verified intermediate Drive copy immediately after the SFT checkpoint is saved and successfully reloaded offline, before post-SFT evaluation. A separate stage manifest outside the run directory records exact relative paths, sizes, and SHA-256 hashes. The stage copy is checked against this inventory. At finalization, the notebook verifies all stage files remain unchanged, adds only missing final-run artifacts without overwriting existing files, checks exact final inventory, and runs the same `verify_run_bundle.py` against the completed Drive copy. Symlinked files and malformed stage manifests fail closed. The final merge is idempotent and can be safely rerun.
