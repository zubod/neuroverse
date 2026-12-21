# External dataset scouting for NEURO CORE N1 (2026-12-21)

## Decision summary

No public dataset found in this first scouting pass can be imported directly as the eight-class, independently human-reviewed NEURO CORE N1 training/evaluation corpus.

Several useful external sources do exist. They should be kept as separately versioned auxiliary sources and never silently relabelled as NEURO CORE task examples. Raw source records, source labels, derived mappings, and any human adjudication must remain distinguishable.

## Candidates

### 1. TraceML — strongest research lead for real human workflow traces

- Source: https://huggingface.co/datasets/TraceML-HF/TraceML
- License shown by Hugging Face: CC-BY-4.0 for the release's own code, schemas, annotations and README; individual raw notebooks retain their original Kaggle licenses. The release says it verified Apache-2.0 for 4,820/4,847 notebooks and default-presumed Apache-2.0 for 27/4,847.
- Scale: 306,522 rows total; human-only split includes 135,791 state rows and 133,125 action rows across 127 competitions. Paired split contains 430 expert human trajectories and 200 agent trajectories across 7 competitions.
- Relevance: observed human coding/workflow trajectories, state/action/intent fields, version transitions and leaderboard outcomes can inform task decomposition, progress measurement, planning and feedback-use research.
- Critical limitation: the release pipeline explicitly runs a Qwen3-1.7B labeler for state/action labels. These annotations are model-generated, not independent human labels. The underlying human-authored notebook trajectories are valuable source material, but the derived labels cannot satisfy our human-review provenance gate without independent review.
- Fit: auxiliary research / source material only. Not direct eight-class training or blind evaluation.
- Import caution: the full release is 11.2 GB; do not copy it wholesale into this repository. Prefer a small, license-verified, task-disjoint subset after schema and provenance audit.

### 2. LogHub HDFS / TraceBench — useful for telemetry and anomaly-diagnosis auxiliaries

- Source: https://github.com/logpai/loghub
- HDFS v1: logs from a private-cloud benchmark workload, traces grouped by block ID, normal/anomaly ground-truth labels assigned using handcrafted rules.
- HDFS v2: over 16 GB, raw and not fully labelled.
- HDFS v3 TraceBench: real IaaS traces with normal and injected-fault scenarios; more than 180 hours and over 370,000 traces, including 17 injected fault types.
- Relevance: system-log parsing, anomaly detection, telemetry summarization and failure-state recognition.
- Critical limitation: normal/anomaly is not one of our eight task labels. HDFS v1 labels are rule-derived, not independent human review. TraceBench fault labels and license/redistribution terms must be inspected at the source before import.
- Fit: auxiliary telemetry benchmark only. Never convert anomaly labels directly into CORE action labels.

### 3. IntentGrasp — useful only as an external intent-understanding comparator

- Source: https://huggingface.co/datasets/yuweiyin/IntentGrasp
- Scale: 262,759 training instances, 12,909 test instances and 470 challenge cases; English, 12 domains; source metadata reports 83.8% human-annotated and 16.2% AI-synthetic examples.
- License: CC-BY-NC-SA-4.0 (non-commercial, share-alike).
- Relevance: intent understanding and ambiguity handling.
- Critical limitation: customer/assistant intent taxonomy is not the eight NEURO CORE task taxonomy; English-only; non-commercial share-alike terms may be incompatible with the project's intended distribution. Its annotation/source mix also requires per-row inspection.
- Fit: research comparison only unless legal compatibility is established. Do not mix into N1's production-intended training set.

### 4. SFT Benchmark Trajectories — promising, but permissions and label quality require filtering

- Source: https://huggingface.co/datasets/Heisenger/sft-benchmark-trajectories
- Scale: 260,753 canonical records across 154,244 task keys, 13 benchmark families and 21 trajectory sources; task-disjoint train/validation/test/protected-evaluation splits.
- Strengths: explicit source provenance, recorded agent completions and expert/reference demonstrations, success/failure/unknown outcomes, verification metadata, training-permission fields and task-disjoint splits. The consumer API documents filtering to permitted sources and excluding protected evaluation tasks from training.
- Critical limitations: Hugging Face lists license as "other", so individual source permissions must be checked. Outcomes are heterogeneous and some are not independently replayed. Several sources are metadata-only. The dataset viewer currently reports a schema-cast error, so use the pinned release/API and validate locally rather than assuming the viewer is authoritative.
- Fit: potential source of auxiliary agent-behavior SFT after permission, payload, provenance and outcome audit. It does not directly provide NEURO CORE's eight labels or a Russian-first benchmark.
- Import caution: do not download all 11.2 GB. First inspect metadata-only selections and identify a small permitted hosted subset; preserve source IDs, revisions, split and task keys.

### 5. TRAJECT-Bench — useful tool-use benchmark, not human-reviewed training data

- Source: https://huggingface.co/datasets/bigboss24/TRAJECT-Bench
- License: MIT.
- Scale: 28 subsets, typically 200 examples each.
- Relevance: tool selection and agent tool-use evaluation across domains.
- Critical limitation: benchmark trajectories are generated/constructed from representative tasks; they are not independently human-reviewed examples of NEURO CORE telemetry or labels. Dataset viewer reports a Parquet read error for at least one subset.
- Fit: possible external tool-use robustness benchmark only, after validating files and task provenance.

### 6. TOUCAN — not eligible as human-reviewed data

- Paper: https://openreview.net/pdf?id=3zrBvf9NLn
- Described as 1.5M tool-agentic trajectories synthesized from tasks in nearly 500 real-world MCP environments.
- Real tool environments improve realism, but synthesized trajectories are still synthetic. Do not treat them as independent human-reviewed evidence.
- Fit: possible future synthetic stress-test material, not the missing reviewed corpus.

## Recommended next steps

1. Prioritize a small TraceML source audit: inspect its datasheet, label-generation pipeline, row schemas, per-kernel license verification and task-level splits. Keep original human trajectory evidence separate from Qwen-generated annotations.
2. Evaluate LogHub TraceBench as a separate telemetry/anomaly auxiliary benchmark; do not map normal/anomaly to CORE action labels.
3. For the primary N1 corpus, continue collecting genuine NEURO CORE observed telemetry and genuinely human-authored task decisions. Use external datasets only where a documented semantic mapping exists and a human reviewer adjudicates each mapped row.
4. Keep a completely separate, blind, independently reviewed 200+ case NEURO CORE evaluation set. Do not use any public benchmark that overlaps with training or has been used for prompt/model tuning as the protected evaluation set.
5. Before any download, pin exact upstream revision, inspect license and data card, compute file hashes, scan for PII/secrets, record provenance, and add an adapter plus tests. Do not add large raw datasets to Git history; store permitted artifacts in a dedicated data store or release with checksums.

## Conclusion

The search did find useful external research resources, especially TraceML for human-authored workflow traces and LogHub/TraceBench for system telemetry. It did not find a ready-made dataset that truthfully supplies our eight NEURO CORE labels with independently human-reviewed decisions and an independent blind test set. We should reuse external evidence selectively, but still create and review our own domain-specific examples.
