# NEURO CORE — Kaggle progress handoff (2026-12-21)

## Source snapshot
The complete Kaggle notebook was copied from:
- Original: https://github.com/zubod/neuroverse/blob/recovery/colab-archives/notebook17a125ac1a.ipynb
- Archived copy in this branch: `neuro-core-n1/notebooks/kaggle_progress_2026-12-21.ipynb`
- Notebook cells: 169 (159 code, 10 markdown)
- Source snapshot size: 815690 characters.

## Repository base
This recovery branch was created from `feature/core-evolution` at commit:
`9bba980833d35452b48fb6b0f943e9bd2c8b8cda47ea046a8374e242d2d2322b`

## Work preserved in the notebook
- New `n1.intel.v1` validator and its structural tests.
- Three intelligence scenarios: unknown-environment research, adaptation after unexpected results, and transfer to a different environment.
- `intel.eval.v1` six-dimension rubric and scenario-specific checks.
- `intel.benchmark.v1` protocol for Mossez-100M and SmolLM2-135M.
- Benchmark executor source and subsequent prompt/tokenizer diagnostics.
- Recorded outputs and diagnostic results from the Kaggle session.

## Important status and caveats
- The original `n1.v1` validator and original evaluation scripts were not intentionally modified.
- The first benchmark executor run is known to be methodologically invalid: its verbose placeholder schema caused prompt copying, and Mossez prompt length exceeded its context window. Do not treat its 0/3 JSON results as a model-quality conclusion.
- Later diagnostics showed a minimal English JSON instruction can work with SmolLM2, while Russian prompting and Mossez still need investigation. No LoRA training was run and no adapter weights were saved.
- The protocol in the archived notebook records `temperature=0.2` alongside `do_sample=false`; temperature is inactive in greedy decoding and should be corrected before a formal benchmark.
- The two downloaded base-model snapshots were stored in the Kaggle runtime cache, not embedded in this notebook or transferred to GitHub. Do not commit model weights or secrets.
- Kaggle editor instability remains unresolved. The saved notebook snapshot is readable in Viewer.

## Continuation rules
- Continue only on this recovery branch or a new research branch derived from it.
- Do not modify `main` / Production.
- Do not overwrite original datasets, validators, or evaluation scripts without explicit review.
- Keep both original models; no larger replacement models.
- No training until dataset audit and benchmark methodology are reviewed.
- Preserve raw model outputs and diagnostic reports; do not overwrite earlier runs.
