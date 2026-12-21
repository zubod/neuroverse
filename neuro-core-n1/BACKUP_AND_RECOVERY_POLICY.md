# NEUROVERSE / NEURO CORE — backup and recovery policy

## Purpose
Prevent loss of research progress when Kaggle/Colab sessions expire or workspaces are reset.

## Storage layers
1. **GitHub research branch** — versioned source of truth for code, tests, schemas, docs, and notebook changes.
2. **Kaggle workspace and saved notebook versions** — active research environment and temporary staging.
3. **Verified ZIP snapshots saved to the iPhone Files app** — independent user-controlled offline copies.

Google Drive OAuth/upload is optional and is not part of the required workflow.

## Save gates
A milestone backup is ready only when:
- coherent code changes are committed to the research branch;
- datasets, notebook, checkpoints, reports, logs, and experiment metadata intended for preservation are included;
- a SHA-256 manifest is generated;
- ZIP CRC, file inventory, sizes, and hashes pass verification;
- the ZIP is visible in Kaggle notebook Output;
- the user has downloaded it and saved it in iPhone Files for an independent local copy.

If the final iPhone download has not happened, mark the snapshot **DEVICE_COPY_PENDING**. Do not describe it as an independent phone backup.

## Naming and retention
Use immutable timestamped names:
NEURO_CORE_<milestone>_<UTC timestamp>.zip

Never overwrite the previous verified archive. Keep at least:
- latest verified snapshot;
- previous verified snapshot;
- last known-good release snapshot.

## Include
- source code, tests, schemas, documentation;
- Kaggle/Colab notebooks and execution metadata;
- original and processed datasets, provenance and split labels;
- model weights/checkpoints and tokenizer/config files;
- evaluation results, confusion matrices, validation logs;
- experiment parameters, random seeds, package versions;
- runtime diagnostics, recovery logs, and a SHA-256 manifest.

## Exclude
- API keys, OAuth tokens, cookies, passwords, private keys, service-account credentials;
- personal data not needed for the experiment;
- caches, virtual environments, and duplicate temporary files.

The backup utility excludes common secret filenames/directories, but no filename filter can detect every secret embedded inside arbitrary files. Review the manifest and avoid putting credentials into notebooks or datasets.

## Restore drill
Verify the ZIP, restore it into a clean directory, and check key files, notebook readability, dataset counts, and checkpoint loadability where applicable. Record the result in the milestone report.

## Current implementation status
The local archive utility, Kaggle milestone helper, iPhone export guide, and unit tests are committed to the isolated feature/core-evolution research branch. The helper is not yet inserted into the user's personal Kaggle notebook, and the tests have not yet been executed in Kaggle. Main/Production remain untouched.
