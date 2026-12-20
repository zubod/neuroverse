# NEUROVERSE / NEURO CORE — backup and recovery policy

## Purpose
Prevent loss of research progress when Kaggle/Colab sessions expire or workspaces are reset.

## Required storage layers
1. **GitHub research branch** — source of truth for code, tests, schemas, docs, and reviewed configuration. Commit each coherent milestone.
2. **Google Drive archive** — independent, dated snapshots containing source exports, notebooks, datasets, model checkpoints, evaluation reports, logs, manifests, and test outputs.
3. **Kaggle output** — temporary staging area only. Never treat a live Kaggle session or its working directory as durable storage.

## Save gates
A milestone is not complete until:
- code and tests are committed to the research branch;
- all generated artifacts are copied into a dated backup package;
- a SHA-256 manifest is generated;
- the ZIP passes integrity verification;
- the package is exported from Kaggle and uploaded to Google Drive;
- the Drive copy is checked by reopening/downloading it and verifying its manifest.

If Drive upload is not yet available, mark the milestone **BACKUP_PENDING** and do not begin destructive cleanup or the next expensive training run.

## Naming
Use:
`NEURO_CORE_<project>_<YYYY-MM-DD>_<HHMM>_<git-short-sha>.zip`

Keep immutable milestone snapshots. Do not overwrite the previous good archive. Keep at least:
- latest verified snapshot;
- previous verified snapshot;
- last known-good release snapshot.

## What to include
- source code, tests, schemas, documentation;
- Kaggle/Colab notebooks and execution metadata;
- original and processed datasets, with provenance and split labels;
- model weights/checkpoints and tokenizer/config files;
- evaluation results, confusion matrices, validation logs;
- experiment parameters, random seeds, package versions;
- runtime diagnostics and recovery logs;
- a manifest with file sizes and SHA-256 hashes;
- a short README describing how to restore and reproduce the milestone.

## What never to include
- API keys, OAuth tokens, cookies, passwords, private keys, service-account credentials;
- personal data not needed for the experiment;
- temporary caches, package caches, virtual environments, or duplicate generated files unless explicitly required.

Use Kaggle Secrets or another secret manager for credentials. Never commit secrets or place them in Drive archives.

## Recovery drill
At least once per milestone, verify the ZIP and restore it into a clean directory. Confirm key files, notebook readability, dataset counts, and checkpoint loadability where applicable. Record the result in the milestone report.

## Current integration status
This policy and the packaging/verification script are committed to the isolated `feature/core-evolution` research branch. Google Drive upload automation is not yet connected. Until it is, export the generated ZIP from Kaggle and upload it to the user's Drive manually; mark the backup pending until the Drive copy is verified. Main/Production remain untouched.
