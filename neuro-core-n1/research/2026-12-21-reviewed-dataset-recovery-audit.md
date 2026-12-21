# Reviewed dataset recovery audit — 2026-12-21

## Objective

Recover the original reviewed N1 training corpus (58 examples) and the independent reviewed evaluation set (200+ cases) without regenerating, relabeling, or silently replacing either dataset.

Expected filenames, confirmed by the saved Colab recovery notebook:
- `train_reviewed_v4.jsonl` — 58 reviewed training examples.
- `eval_reviewed_v1.jsonl` — 200+ independent held-out cases.

The Colab notebook instructs the runtime to mount Google Drive, search `/content/drive/MyDrive` and `/content` recursively for these exact filenames, and request a device upload if either is missing. It explicitly prohibits renaming synthetic data as reviewed data. The validator checks structure, but provenance and human review still require separate evidence.

## Search completed

### GitHub

Inspected the repository's 16 current branches and their recursive Git trees. No file named `train_reviewed_v4.jsonl` or `eval_reviewed_v1.jsonl`, and no similarly named reviewed JSONL corpus, was present in the tracked trees.

The following recovery materials exist:
- `recovery/colab-archives/notebook17a125ac1a.ipynb` — 169 cells; it contains the Kaggle research history and generated candidate-dataset workflow, but no embedded reviewed 58-example corpus.
- `recovery/colab-archives/NEURO_CORE_FULL_BACKUP.ipynb` — 75 cells; no occurrence of either reviewed dataset filename.
- `recovery/colab-archives/NEURO_CORE_RECOVERY_20261220_151615.zip`
- `recovery/colab-archives/NEURO_CORE_RECOVERY_20261220_151859.zip`

A previous audit note reported that two 7,072,705-byte recovery ZIPs contained only eight environment/runtime files and no reviewed JSONL corpus. In this continuation I independently confirmed the exact two ZIP entries and their Git SHA-256 blob IDs, but did not re-download their binary payloads in this session. The updated Colab recovery notebook now downloads both exact GitHub archives, verifies each against its Git blob SHA-256, and scans their members for the two required JSONL filenames. The result of that runtime scan is still pending.

The separate branch `recovery/neuro-core-kaggle-progress-2026-12-21` preserves the 169-cell Kaggle notebook snapshot and a handoff document. Its tracked data directory contains only the seed files (`train_v2.jsonl`, `eval_v2.jsonl`, and older smoke files).

### ChatGPT Library

The Library contains `NEURO_CORE_N1_Colab_Mobile.ipynb` and a duplicate `NEURO_CORE_N1_Colab_Mobile(1).ipynb`, plus `NEURO_CORE_N1_Training_Backup.ipynb`. The Colab notebook has the exact Drive-search and upload recovery instructions described above.

A recursive metadata listing of the Library returned 84 items. No standalone `.jsonl` training/evaluation dataset file was present in that listing. This does not inspect files stored in Google Drive or inside the GitHub ZIP archives.

## Data that must not be misclassified

The Kaggle notebook records generated candidate sets:
- `synthetic_candidates_v2.jsonl` — synthetic candidate data.
- `synthetic_candidates_v3.jsonl` — 80 records, 8 task classes × 10; 5 corrections; SHA-256 `d3faf1712e978b2b4141a3dd53fe2ff6c2b8472200599d59f263e88cf91e3e7d`.

The V3 set was explicitly left with review status `pending`. It is not the 58-example reviewed training corpus and cannot be promoted to reviewed status by renaming or by passing structural validation.

Current checked-in seed data remain 18 training examples and 12 evaluation examples. They are smoke-test data only. No new model training was started.

## Recovery gates

A candidate source may be accepted only after:
1. Exact filename and source location are recorded.
2. SHA-256 is calculated before copying.
3. JSONL parsing and the existing N1 schema validator pass.
4. Training set has exactly 58 records, all eight task classes represented, and no duplicate examples.
5. Evaluation set has at least 200 records, at least 10 cases per class, and no duplicate inputs.
6. Exact train/evaluation input overlap is zero.
7. Human-review provenance is independently confirmed; schema validity alone is insufficient.
8. The original source is preserved; destination files are never silently overwritten.

If multiple different valid candidates are found for the same filename, stop and preserve all candidates rather than selecting one automatically.

## Next action

Continue recovery from the actual mounted Google Drive and the two GitHub ZIP payloads. Prefer exact-file discovery over reconstructing the dataset from notebook snippets. Until the original files pass the gates above, keep the classifier-training command blocked and use only deterministic CORE plus the existing smoke tests.


## New recovery tool

Added `notebooks/NEURO_CORE_REVIEWED_DATA_RECOVERY.ipynb` to `feature/core-evolution`. It is a standalone Colab recovery notebook that:
- mounts the user's Google Drive;
- scans the mounted Drive and Colab workspace for the two exact filenames, including ZIP members;
- validates record counts, N1 action structure, all eight task classes, duplicate inputs, and train/evaluation overlap;
- stops on ambiguous different versions;
- preserves source files and writes a timestamped recovery ZIP plus a Drive backup only when both datasets pass structural gates;
- marks provenance as pending independent confirmation and never starts training.

The notebook was committed as a separate research artifact. Its JSON structure was fetched back from GitHub and parsed successfully (4 cells, 2 code cells). The Python cell still requires execution in Colab for runtime validation.

## Access limitation

The Google Drive connector is currently disabled by administrator policy in this ChatGPT environment. Therefore the Drive contents cannot be searched directly from this session. The new Colab notebook performs that search from the user's authenticated Colab runtime instead. No Drive files have been modified by this audit.


## Verification after commit

Added `tests/test_reviewed_dataset_recovery_notebook.py` to parse the notebook's Python cell with `ast.parse` and assert that the recovery notebook references both exact dataset names while containing no training invocation.

GitHub Actions run **#103** for commit `2654e345933aa5b5c9981c9aa33a60bd07221ca9bee563862910cf98ca306a29` completed with conclusion `success`. The workflow compiled the Python scripts, validated synthetic and seed datasets, ran the full unittest discovery suite (including the new notebook test), and passed the package-audit CLI check.


## Second-stage archive recovery update

The `recovery/colab-archives` branch contains two additional full-size ZIPs:
- `NEURO_CORE_RECOVERY_20261220_151615.zip` — 7,072,705 bytes; Git blob SHA-256 `b69b7c177b3819dcbc6bd172aa5be45d941ccd4f457bc39399b03b6095d34df0`.
- `NEURO_CORE_RECOVERY_20261220_151859.zip` — 7,072,705 bytes; Git blob SHA-256 `9d46d1ed0e4d9bc79bdbb9e96b53e3e8d67d46b0fd13f4a88c8f737766f20b75`.

The recovery notebook now downloads these exact public archive URLs into a temporary Colab directory, verifies the Git object hash (SHA-256 of `blob ` + byte length + NUL + payload), and lets the existing ZIP-member scanner inspect them. Download failure or hash mismatch is reported and does not modify the source archives. The scan still requires the exact original filenames and all data-quality gates; it never creates replacement reviewed data.

Changes committed to `feature/core-evolution`:
- Recovery notebook update commit: `931654cbbb6141ae9e3606659e5a6db85fdaacf2dd87be6d33d7afaeb18d8b8b`.
- Notebook test update commit: `b2cc08640b19998739e5c15ee8ed0d6000fc5347fce1861ae2fb641b952eaeca`.
- GitHub Actions run **#107** completed successfully for the notebook hash-verification change: https://github.com/zubod/neuroverse/actions/runs/50798019720.

This validates repository syntax and the test suite, not the contents of the ZIPs or the recovered datasets. The actual archive scan still needs to run in Colab with Drive mounted.


A follow-up unit test now extracts and executes the notebook's Git-blob hash helper against a known SHA-256 test vector. This passed in GitHub Actions run **#109** for commit `9dc24050c23317ade227b54442a9c414e151a6458eeb76df3f97034b9e8f1a75`: https://github.com/zubod/neuroverse/actions/runs/50798200743. All workflow steps completed successfully. This confirms the hash-verification algorithm in CI; it does not mean the Colab archive scan has run.


## Archive cleanup and recovery notebook correction — 2026-12-21

At the user's request, removed the two audited 7,072,705-byte recovery ZIP files from `recovery/colab-archives`:
- `NEURO_CORE_RECOVERY_20261220_151615.zip` — deletion commit `16bce7f0cae72599b400699b400ded7b0173faa16cb1198892f940f57b0aed69`.
- `NEURO_CORE_RECOVERY_20261220_151859.zip` — deletion commit `f7195217f87ac418851764d22a0134017a94dc58f25ca312d1dc5330d965f045`.

The branch listing was fetched after deletion: neither ZIP remains. The original 169-cell notebook, full backup notebook, logs, and other branch contents remain present. Git history retains the prior archive objects.

Because the recovery notebook still referenced those deleted ZIP URLs, removed the stale remote-download and Git-blob verification block. The notebook now searches the mounted Google Drive and Colab workspace, including ZIP files found there. If either exact reviewed dataset filename is missing, it offers a direct device-upload fallback; only the two exact expected basenames are accepted and every upload passes the same structural checks. Ambiguous distinct candidates still stop recovery. No training is started.

Verification:
- Actions run #110: success (prior repository validation).
- Actions run #111: failed because its test still expected the now-deleted ZIP references.
- Updated the notebook test to assert the new no-ZIP behavior; Actions run #112: success.
- Added assertions for the exact-name device-upload fallback; Actions run #113: success.
- Run #113 validated Python compilation, candidate/smoke dataset checks, split separation, RepairController V4 tests, and package audit.
- These CI runs validate repository code and synthetic/smoke coverage only. They do not prove that the original reviewed datasets have been recovered or independently reviewed.

Current blocker remains unchanged: the authenticated Google Drive scan must run in Colab (or the original files must be uploaded through the notebook). Until then, the 58-example reviewed training corpus and 200+ independent evaluation set remain unrecovered, and classifier training remains blocked.


## Independent evaluation safeguards — 2026-12-21

Strengthened the classifier evaluation path before any reviewed-data training is attempted:
- Added `scripts/classifier_eval_data.py` to reject duplicate evaluation inputs after whitespace/case normalization.
- Rejects malformed `must_not` lists, repeated forbidden labels, and contradictory labels where `must_task` is also forbidden.
- Adds an exact normalized train/evaluation input-overlap gate. Any overlap stops evaluation; a clean split is recorded as `train_eval_exact_overlap: 0` in the report.
- `evaluate_task_classifier.py` now loads the training set explicitly (default seed path for smoke runs) and checks it against the held-out evaluation file before model inference.
- Updated the reviewed Colab notebook and the Kaggle synthetic smoke notebook to pass the exact training path to the evaluator.

Tests cover valid evaluation rows, duplicate normalized inputs, contradictory/duplicate forbidden labels, overlapping train/evaluation inputs, and a clean disjoint split.

GitHub Actions:
- #119 success — evaluator import cleanup.
- #120 success — new held-out validation tests.
- #121 success — Kaggle notebook overlap-guard wiring.
- Earlier recovery checks #112, #113, #114 and report validation #115 also completed successfully.

These are software safeguards only. They do not establish dataset provenance, human review, model accuracy, or readiness for deployment. No classifier training or release was performed.
