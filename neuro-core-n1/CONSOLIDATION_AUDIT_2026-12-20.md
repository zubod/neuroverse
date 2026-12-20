# NEURO CORE consolidation audit — 2026-12-20

## Scope and safety boundary

This audit reviewed the uploaded `NEURO_CORE_FULL_BACKUP.ipynb` from `recovery/colab-archives`, the N1 research branch, the CORE EVOLUTION branch, the committed supervisor/repair/orchestrator modules, the capability registry, backup tooling, tests, and GitHub Actions results.

No changes were made to `main`, Vercel Production, or the live NEUROVERSE runtime. This report is a research status record, not a production-readiness claim.

## Repository topology

- `feature/neuro-core-n1` is the N1 research baseline.
- `feature/core-evolution` is 24 commits ahead of N1 and contains the capability-registry prototype, proposal schema, backup policy/tooling, and supporting tests.
- `recovery/colab-archives` is 26 commits ahead of N1 and contains the uploaded notebook plus two recovery ZIPs, in addition to the research work.
- The latest observed `feature/core-evolution` GitHub Actions run (commit `c29f9ee3`) completed successfully. It compiled Python, checked shell syntax, generated and validated synthetic splits, checked train/eval prompt separation, validated seed datasets, ran the full unittest discovery suite, and checked the package-audit CLI.
- Earlier Actions runs failed specifically at the RepairController V4 test step; later runs passed. Keep the failed history as evidence of iterative repair rather than presenting the whole history as uniformly green.

## Notebook evidence

The uploaded notebook is valid nbformat 4 JSON with 75 cells: 68 code cells and 62 code cells containing saved outputs. Execution counters are null in the exported snapshot, so saved output and Colab execution metadata—not execution_count—are the evidence of previous runs.

The notebook records:
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA available, Tesla T4 at the time of one captured runtime check.
- An early Git clone failed because Colab could not prompt for GitHub credentials. A later archive-based restore succeeded and found the expected N1 files.
- Seed data validation succeeded for 18 training and 12 evaluation examples.
- Free-form Mossez and SmolLM2 generation produced no valid JSON object on the 12-case evaluation set (0 schema-valid rate and 0 task accuracy in those recorded runs).
- A small Mossez SFT smoke run completed with reported training loss 3.2020 over 1.89 epochs, but the resulting model still scored 0 schema-valid rate and 0 task accuracy on the recorded 12-case set.
- Deterministic supervisor and task-sequencing prototype tests passed in the notebook.
- A simulated executor produced synthetic evidence such as 64 sampled nodes. This is not live NEUROVERSE telemetry.
- RepairController V2 had a demonstrated bypass: `new_incident()` reset the attempt count and permitted another attempt after STOP. V3 removed that reset path and later persistence/integration checks passed.
- The notebook's first V3 persistence audit failed 3 of 4 checks due to a serialization/load defect; a later revised V3 audit passed 4/4.
- The notebook's first V4 evidence/persistence implementation had defects: restart/load failed, and a journal-consistency test initially failed. A later patch added cross-checking between evidence registry and journal; the tampered-journal recheck then passed.
- A later persistence check reported 4/5 because it compared an event name exactly to `INCIDENT_CLOSED`, while the implementation writes `INCIDENT_CLOSED:<evidence_id>`. This is an assertion/contract mismatch that should be made explicit in future tests.
- The final committed `scripts/repair_controller_v4.py` is a separate, hardened module using a host-supplied HMAC key, authenticated state, HMAC-linked journal, atomic writes, state validation, and replay checks. Do not confuse this committed module with earlier ad-hoc class definitions in the notebook.

## Current implemented research components

### N1 supervisor

`scripts/core_supervisor_v4.py` defines the eight-task allow-list, checks boolean telemetry state, blocks unsafe or premature tasks, provides deterministic fallback selection, and latches STOP. It authorizes proposals; it does not execute tasks or perform repairs.

### RepairController V4

`scripts/repair_controller_v4.py` implements bounded repair attempts (default five), authenticated persistence, event-chain integrity, interruption lockout, evidence registration, and evidence validation. The HMAC key must be supplied by a trusted host secret store. A Python test key is only a test fixture, not a production secret-management solution.

### Repair orchestrator

`scripts/core_repair_orchestrator.py` connects supervisor authorization to a trusted host-supplied callback. The model does not provide executable repair code. The callback and its verification remain host responsibilities. This is a research interface, not a browser/WebLLM integration.

### CORE EVOLUTION registry

`core_evolution/registry.py` stores capability proposals and lifecycle transitions in an append-only JSONL event log. It requires sandbox evidence, independent holdout evidence (>=85% accuracy, schema-valid, zero forbidden actions), and a human-operator approval receipt before activation.

Limitations are correctly documented: the registry does not authenticate the human approver, verify cryptographic receipts, execute capabilities, create a hardened sandbox, or integrate with production CORE. Evidence fields are caller assertions unless produced and authenticated by an independent trusted evaluator. The JSONL store is single-writer.

### Backup tooling

`scripts/backup_workspace.py` creates ZIPs with SHA-256 manifests, verifies CRC/path/manifest/hash consistency, and restores into a destination. It excludes common secret-like filenames and directories, but cannot detect every secret embedded in arbitrary notebook outputs or source text. The user must still inspect outputs and save the final ZIP to iPhone Files.

## Dataset and model readiness

- The committed seed data are 18 train and 12 eval examples; insufficient for meaningful generalization claims.
- The generated 256 train / 200 eval synthetic split is pipeline coverage only, not human-reviewed evidence.
- A prior 58-example reviewed training set is referenced in project notes but is not present in the current research branch; its provenance and exact contents must be recovered before use.
- Release target remains at least 200 independently reviewed held-out examples, at least 10 per class, with no train/eval leakage; at least 85% task accuracy, zero forbidden actions, and deterministic schema enforcement.
- Do not train on the held-out set. Do not select a model from synthetic metrics.

## Blocking gaps before Kaggle model work

1. Recover and audit the missing reviewed training set and any prior experiment artifacts/checkpoints.
2. Build or curate the independently reviewed 200+ held-out benchmark with provenance and class balance.
3. Run the research test suite in a clean Kaggle session from the current `feature/core-evolution` branch.
4. Connect supervisor decisions to real telemetry and a real executor; replace notebook simulation fixtures.
5. Integrate the repair orchestrator with a host-controlled WebLLM lifecycle adapter and test on iPhone.
6. Implement an actual isolated capability sandbox and independent evidence producer before any new capability can be activated.
7. Only then resume model comparison/training and evaluate mobile export, memory, latency, load/unload stability.

## Kaggle continuation plan

Use the new `NEURO_CORE_KAGGLE_CONTINUATION.ipynb` in this branch. It clones the public research branch without requiring a GitHub token, runs CPU-compatible validation and tests, then creates and verifies a timestamped backup. It deliberately does not start GPU training. If Kaggle GPU access is unavailable, the audit and backup stages can still run on CPU.

## Privacy note

The uploaded notebook's Colab execution metadata includes account-identifying fields (display name and numeric account identifier). They are not API credentials, but should be removed from any sanitized copy before further public redistribution. Review notebook outputs for credentials before sharing any copy publicly.
