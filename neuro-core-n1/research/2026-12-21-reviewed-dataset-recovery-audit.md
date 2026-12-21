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

The two ZIP files were inspected from their binary payloads (each 7,072,705 bytes). Both contain only eight environment files: installed package information, a manifest, and standard runtime sample CSV/JSON files. Neither contains a reviewed JSONL corpus. The ZIP contents therefore do not recover either required dataset.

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
