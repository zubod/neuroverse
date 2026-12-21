# External source deep audit: TraceML and LogHub (2026-12-21)

## Executive decision

Neither source is eligible for direct inclusion in the primary NEURO CORE N1 supervised corpus. TraceML is a potentially useful, separately versioned research source for long-horizon workflow and feedback analysis. LogHub/TraceBench is a potentially useful auxiliary telemetry/anomaly corpus, but its research-only terms and explicit lack of sanitization make it unsuitable for importing into the product or model-training set without further permissions and privacy review.

No raw data was downloaded or copied into this repository.

## TraceML-HF/TraceML

Source: https://huggingface.co/datasets/TraceML-HF/TraceML
Toolkit: https://github.com/JerryYan123/TraceML

### What the data actually contains

The release has separate state and action tables:
- Paired state: 15,206 rows (13,692 human, 1,514 agent), seven competitions.
- Paired action: 14,726 rows (13,412 human, 1,314 agent), seven competitions.
- Humans-only state: 135,791 rows, 127 competitions.
- Humans-only action: 133,125 rows, 127 competitions.
- The paired subset represents 430 expert human trajectories and 200 agent trajectories; humans-only adds 4,035 human trajectories.

An action row contains fields such as `coarse_actions`, `fine_actions`, `intents`, `magnitude`, `score_effect`, `goal_nl`, `diff_summary`, old/new score and version metadata, and human/agent indicators. The published action taxonomy has ten coarse ML-development action categories and six intents (exploration, optimization, pivoting, debugging, restructuring, verification). These are not NEURO CORE's eight task labels.

### Label provenance: important distinction

The split name `humans_only` means the underlying Kaggle workflow/kernel trajectories are human-authored. It does **not** mean every state/action annotation was independently labelled by a human.

The published pipeline includes a dedicated labeling stage. The associated TraceML state/action labelers are Qwen3-1.7B models fine-tuned on schema-constrained labels from a larger GPT teacher. Thus the derived task/action annotations are model-generated labels. They cannot be treated as independently human-reviewed labels or passed into N1's human-review provenance gate.

The original human-authored notebooks could be reviewed independently by a human, but that is a separate, expensive adjudication task. The source is English ML competition code and iterative Kaggle work, not NEURO CORE telemetry. It can inform general workflow/feedback research but does not directly train our eight-way task selector.

### Licensing and privacy

The dataset card lists CC-BY-4.0 for the release's code, schemas, annotations and README. Raw notebook files retain individual Kaggle licenses. The publisher reports 4,820 of 4,847 notebook licenses verified as Apache-2.0 through Meta Kaggle Code presence and 27 as default-presumed Apache-2.0. Any future raw-notebook use must inspect the per-kernel license record and not rely on the aggregate statement alone.

The publisher reports redacting 28 unique email addresses across 24 kernels and stripping notebook outputs to reduce incidental PII. This is useful mitigation, not proof that every notebook is free of secrets or personal data. A separate secrets/PII scan remains mandatory.

### Decision

- Do not map TraceML's generated action/intent labels to the eight CORE task labels.
- Do not mix TraceML into N1's train or blind evaluation data.
- Keep it as a possible auxiliary research benchmark for planning, iteration, and feedback-use analysis only.
- If later used, pin the exact upstream revision, retain source IDs and task-level splits, inspect per-kernel licenses, scan any selected payload, and keep model-generated labels explicitly marked as such.
- Do not download the full multi-gigabyte release.

## LogHub HDFS_v3 / TraceBench

Sources:
- https://github.com/logpai/loghub
- https://github.com/logpai/loghub/blob/master/HDFS/README.md
- https://zenodo.org/records/8196385

### Technical fit

TraceBench is based on instrumented HDFS traces from a real IaaS environment. The project describes more than 180 hours of collection, 364 files, more than 370,000 traces, and 17 injected functional/performance faults plus real system bugs. The processed artifacts include `normal_trace.csv`, `failure_trace.csv`, `eventId.json`, `normal_taskId.json`, and `failure_taskId.json`.

This is useful for a distinct telemetry parsing, anomaly recognition, and failure-diagnosis auxiliary task. It does not provide NEURO CORE's eight task-selection labels. Normal/failure or injected-fault labels must not be relabelled as `diagnose_runtime`, `propose_recovery`, or any other CORE task without a separately designed and human-adjudicated mapping.

### Licensing and privacy

LogHub states that datasets are freely available for research or academic work, subject to attribution and inclusion of the license notice. This is not a broad permissive commercial redistribution grant. The LogHub project also explicitly warns that many logs are not sanitized, anonymized, or modified. The HDFS_v3 TraceBench archive is listed at approximately 567.4 MB compressed (about 2.96 GB raw according to the LogHub catalog).

### Decision

- Do not import raw LogHub logs into this repository, training set, or shipped model at this stage.
- Treat it as a research-only auxiliary benchmark candidate, pending purpose/rights review and privacy inspection.
- If later approved, use a small sampled subset, preserve original labels, include required attribution/license notice, scan identifiers/secrets, and store it separately from the eight-class N1 corpus.

## ByteDance Reflex: llm-training-alert-trace

Source: https://huggingface.co/datasets/bytedance-research/llm-training-alert-trace
Associated paper: https://doi.org/10.1145/3803437.3805245

### Technical fit

This is the strongest newly identified telemetry candidate for a separate runtime-diagnosis auxiliary experiment:
- 98 production LLM-training jobs.
- 344,273 rows in total, approximately 47.9 MB.
- The source contains job metadata and chronological node alert events.
- Job metadata includes GPU generation and node-health ground truth (`normal` / `faulty`); event rows contain job ID, pseudonymous node IP, event time and event type.
- The paper reports a study of 2,943 LLM-training failures over six months; the released dataset itself contains 98 job directories, so do not equate the paper's full study size with the public release size.

### Provenance, licensing and privacy

The Hugging Face card declares CC-BY-4.0. The publisher describes the records as anonymized production alert traces. Direct identifiers are removed or transformed; IPs become pseudonymous IPv6-form tokens that may recur across jobs, timestamps are shifted independently per job while preserving relative intervals, and user IDs, cluster names and proprietary error messages are removed or tokenized.

The released health labels are described as ground truth in job metadata, but the card does not establish that each label was independently human-reviewed. They are operational node-health labels, not human decisions among NEURO CORE's eight tasks.

### Decision

- Eligible for a separately versioned, attribution-compliant auxiliary telemetry experiment after pinning the exact dataset revision and auditing actual rows.
- Potential use: test or train a small normal/faulty node-health detector that supplies bounded evidence to the deterministic CORE diagnosis stage.
- Not eligible for direct N1 eight-class task-selection training, the blind N1 evaluation set, or any claim of human-reviewed task labels.
- Preserve pseudonymous node tokens and job grouping only within this source's evaluation scope; do not treat tokens as unlinkable. Keep all source labels separate from CORE action labels.
- Before any training, inspect event and health-label distributions, pin hashes, and prevent leakage across jobs. Because pseudonymous node tokens may recur across jobs, a simple random job split is not sufficient: jobs sharing a node token must remain in the same connected split component. `scripts/audit_reflex_alert_trace.py` validates the JSONL schema, reports aggregate-only statistics, and computes these connected components without emitting tokens or job IDs. Its tests are in `tests/test_reflex_alert_trace_audit.py`. No model training was run as part of this audit.

## ARISE incident-triage datasets: hold pending rights and annotation audit

Source: https://zenodo.org/records/21096887

ARISE advertises microservice telemetry windows paired with incident tickets, plus gold relevance relations. The simple Online Boutique archive is 29.4 MB and the simple OpenTelemetry Demo archive is 4.4 MB, making them attractive for a later small inspection. However, the Zenodo record does not expose a clear reuse license in the available metadata, the paper is described as under double-blind review, and the public record does not establish whether the gold relevance judgments were human-authored or model-generated. Keep this source on hold: do not download for training or import until the archive README confirms license, annotation method, and source permissions.

## Consequences for N1

1. The primary bottleneck remains the missing genuine, row-level human-reviewed NEURO CORE decisions and a separate blind reviewed evaluation set.
2. External data can support auxiliary robustness research, but cannot truthfully replace domain-specific reviewed labels.
3. No synthetic or model-generated labels are promoted to human-reviewed status.
4. The Reflex source may support a separate telemetry health detector; it must not be confused with the eight-way N1 language model.
5. No model training was run as part of this source audit.
6. The strict provenance gates remain unchanged.


## Cloud-OpsBench: strongest external diagnostic-process evaluation candidate

Sources:
- Dataset: https://huggingface.co/datasets/LLM4Ops/Cloud-OpsBench
- Paper: https://arxiv.org/html/2603.00468v3
- Canonical implementation: https://github.com/LLM4Ops/Cloud-OpsBench

### Why it is unusually valuable

The current v1.0.1 distribution contains 754 runtime-verified incident cases across 57 fault types, eight fault categories, and two Kubernetes microservice workloads (550 Online Boutique, 204 TrainTicket). The release contains 27,104 files and is approximately 3.84 GB. The Hugging Face card declares MIT; original notices for embedded third-party source files remain applicable.

Unlike ordinary synthetic benchmark rows, each case was realized and verified in a live Kubernetes testbed, then frozen as a state snapshot. Its process annotations are not simply accepted from an automatic labeler: two auditors with practical Kubernetes/cloud-fault diagnosis experience independently review every annotation, and a third senior practitioner adjudicates disagreements. The paper reports that 9.4% of annotations were revised after this review and then automatically revalidated. The individual reviewer identities are not published, so we preserve the published methodology rather than inventing reviewer IDs.

The process labels encode milestones, prerequisite ordering, admissible tool uses, and evidence patterns. The paper explicitly distinguishes this process-level ground truth from a single prescribed expert command sequence. The benchmark can therefore evaluate whether an agent gathers adequate evidence, not just whether it guesses the right root cause.

### Limits for NEURO CORE

- The labels concern Kubernetes root-cause diagnosis and evidence acquisition, not NEURO CORE's eight task-selection classes.
- The cases are English and operationally specific to Online Boutique and TrainTicket.
- The release has no official train/validation/test split.
- Golden trajectories are separate auxiliary artifacts; the paper's human-review statement specifically establishes the review of process annotations, not that every golden trajectory is a human-authored demonstration.
- This is not a replacement for the missing balanced, row-level reviewed eight-class N1 training/evaluation corpora.

### Decision and safe use

- Do not use the release to train N1 or tune its prompts.
- Reserve it as a sealed external benchmark for the future diagnose_runtime capability of the integrated CORE.
- During evaluation, expose only the incident query, diagnostic tool definitions, and observations returned by the snapshot-backed interface. Keep root-cause labels, fault-object labels, milestone files, and golden trajectories hidden until scoring.
- Score outcome correctness and process quality separately: root-cause accuracy, milestone coverage, evidence closure, evidence-order consistency, and efficiency.
- The dataset is large; do not download all 3.84 GB. If integration becomes necessary, fetch only selected case snapshots and their matching process labels, verify manifest hashes, and retain source notices.
- A machine-readable pinned manifest is stored at research/cloud_opsbench_external_eval_manifest.json.

This is the best current external human-reviewed process-evaluation source found for runtime diagnosis, but it does not unblock N1's primary eight-class training gate.

## UCI Incident Management Process Enriched Event Log

Source: https://archive.ics.uci.edu/dataset/498/incident%2Bmanagement%2Bprocess%2Benriched%2Bevent%2Blog
DOI: https://doi.org/10.24432/C57S4H

The UCI release contains 141,712 event rows across 24,918 incidents and 36 attributes. It was extracted from the audit system of a ServiceNow instance used by an IT company, enriched with relational data, and anonymized. The dataset is CC-BY-4.0. It records an eight-level incident-state process, reassignment/reopen/update counts, SLA status, timestamps, categories, urgency, priority, and anonymized actor/group/location identifiers.

This is genuine observed process history, not a human-reviewed NEURO CORE decision corpus. The repository description explicitly says textual-information attributes are not included; missing values mean unknown information, and duplicate rows can occur because not all process attributes are represented. It can support a separate structured process-transition experiment, but it cannot train the Russian-first N1 language model directly.

If used later:
- preserve complete incident sequences and split by incident ID, never by individual event row;
- exclude anonymized person, caller, assignment, and location identifiers from model features;
- avoid using resolved_at or closed_at as predictors when forecasting completion, because closed_at is the target and resolved_at is highly correlated with it;
- keep the process-transition experiment separate from the N1 eight-class task corpus.

Decision: retain as an auxiliary process-mining candidate only; do not import or train it in the current N1 pipeline.


## AgentProcessBench: human-annotated process-quality benchmark

Sources:
- Dataset: https://huggingface.co/datasets/LulaCola/AgentProcessBench
- Paper: https://arxiv.org/abs/2603.14465
- Project: https://github.com/RUCBM/AgentProcessBench

The current Hugging Face release declares MIT and contains 1,000 trajectories (250 each from BFCL, GAIA-dev, HotpotQA, and tau2) with 8,509 human step annotations. The paper reports 89.1% inter-annotator agreement. The labels distinguish correct steps, neutral/exploratory steps, and incorrect/harmful steps; the benchmark also applies an error-propagation rule to dependent later steps. The trajectories were generated by five source models and then annotated by human experts, so they are not human-authored demonstrations.

This is a potentially useful external benchmark for evaluating whether a future NEURO CORE agent distinguishes productive work, safe exploration, and harmful actions. It is not a source of the eight NEURO CORE task labels and does not directly train the Russian-first N1 task selector.

Licensing caveat: although the Hugging Face card declares MIT, the underlying trajectories come from four other benchmark families. Their source-specific terms and redistribution rights must be audited before reuse; the top-level MIT metadata alone is not treated as sufficient proof that every embedded upstream artifact can be redistributed or used to create derivatives.

Decision:
- Do not use AgentProcessBench for N1 training or its primary eight-class evaluation.
- Keep it as a candidate external process-quality benchmark only, pending source-license audit.
- If approved later, keep all step labels hidden from the model until scoring and preserve original source IDs and subset boundaries.
- A machine-readable provenance manifest is stored at research/agent_process_bench_external_eval_manifest.json.

## m&m's multi-step planning dataset: hold because of conflicting terms

Sources:
- Hugging Face: https://huggingface.co/datasets/zixianma/mnms
- Project: https://mnms-project.github.io/
- Research Use Agreement: https://www.ub.edu/mnms-2/documents/data_use_agreement.pdf

The dataset reports 4,427 raw task-plan examples, 1,565 plans verified by three human annotators, and an 882-example filtered evaluation subset. It is relevant to multi-step planning in the abstract, but its tools and tasks are multimodal API workflows rather than NEURO CORE telemetry and autonomy.

There is a material licensing conflict: the Hugging Face card declares MIT, while the organizers' Research Use Agreement grants research use only, prohibits redistribution and derivative works without written permission, and requires case-by-case approval for non-academic research use. The stricter organizer agreement cannot be ignored based solely on the mirrored card metadata.

Decision: do not download, train on, or redistribute this dataset unless the organizers clarify the controlling terms and grant the required permission. It remains on hold.



## Historical NEURO CORE telemetry: usable as regression evidence, not as reviewed training data

Two distinct reportVersion 1 diagnostic exports from 2026-12-19 were found in the user's Library. A second stored copy of the 15-cycle report was content-identical and was deduplicated; no raw report, device identifier, app URL, or user-agent was copied into the repository.

Aggregate findings:
- Run A: 15 observed cycles, 12 signal-history entries, all 12 using the same target set (12, 34, 56), intensity range 0.50–0.99, and mean activity delta about +0.0303. The app self-model reported 15/15 full successes, while the recent log still contained four skipped duplicate/general tasks; only two task objects were present in memory and 15 artifacts were counted.
- Run B: 12 observed cycles, 12 signal-history entries, six distinct target sets, intensity range 0.28–0.62, and mean activity delta about +0.0239. The app self-model reported 0/12 full successes and a partial last outcome; three task objects and two artifacts were present, with five skipped duplicate/general tasks in the recent log.
- In both runs, all 12 recorded signals were marked modelAccepted=true. This field records acceptance by the application, not independent proof that the action was safe or that the task achieved its intended objective.

These reports are real observed telemetry, but both originate from the same owner's device/project and are not independent samples. They have no row-level human review record and must not enter the normal N1 training or blind-evaluation datasets. The first report's repeated target set and high intensity, together with the difference between the two self-model summaries, are useful regression evidence: a model-accepted signal and an app-reported success rate must not be treated as independent safety or quality proof.

The report also exposed a missing layer in the research supervisor: core_supervisor_v4.py authorizes the task but does not validate numeric signal parameters. scripts/signal_guard.py now adds a separate fail-closed check for intensity (project cap 0.51), exactly three unique integer node indices in the 64-node network, and malformed/non-finite values. It blocks intensity 0.62 and 0.99 rather than clipping them. The 0.51 limit is a conservative software bound for the project, not a claim of biological safety. This guard remains research-only and is not connected to the live browser runtime.

The current browser diagnostic exporter is reportVersion 9; future evidence collection should use that version, retain complete cycle-to-operation linkage, and continue to mark all new rows pending_review until an actual human review occurs.


## MASSIVE ru-RU + RuBERT-tiny2: strongest Russian-language auxiliary foundation

Sources:
- Dataset: https://huggingface.co/datasets/AmazonScience/massive
- Dataset card/format: https://github.com/alexa/massive
- Paper: https://aclanthology.org/2023.acl-long.235/
- Encoder: https://huggingface.co/cointegrated/rubert-tiny2

### Dataset evidence

The official ru-RU split is 11,514 train, 2,033 validation, and 2,974 test utterances. MASSIVE spans 60 intents, 55 slot types, and 18 domains. It was created by localizing human-created English SLURP utterances into Russian through professional translators. The Russian rows include multiple obfuscated Mechanical Turk judgments with intent, slot, grammar, spelling, and language-identification scores. The official README documents the full score meanings and the original train/dev/test partition.

The dataset is CC-BY-4.0. The original source is the official Amazon MASSIVE 1.1 archive; Russian rows are unchanged between 1.0 and 1.1, while 1.1 adds Catalan. The Hugging Face snapshot at 6d9e43756289aa637fe5927c51a9e4329528deec is a converted Parquet mirror, not the raw JSONL input; the Colab workflow therefore downloads the official archive, extracts only ru-RU.jsonl, and records archive/file SHA-256 values.

### Quality policy

A separate auxiliary filter now accepts only rows with at least two distinct judges and unanimous exact intent match (intent_score=1), valid slot judgments (1 or 2), grammar score at least 3, spelling score 2, and language identification "target". It removes worker IDs from derived records and retains the original 60-class intent labels. The source does not provide row-level review timestamps; the pipeline explicitly keeps review_timestamp=null and never fabricates dates.

The resulting records are marked external_human_judged and are not accepted by the primary N1 human-review loader. This is intentional: MASSIVE's human quality judgments are strong external provenance for Russian NLU, but they are not human review of NEURO CORE's eight telemetry-driven task labels.

### Compact Russian encoder candidate

cointegrated/rubert-tiny2 is a Russian-focused BERT encoder with 29.4M parameters, approximately 118 MB of FP32 weights, an 83,828-token vocabulary, and a documented 2,048-token sequence capacity. The model is MIT-licensed and pinned to e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae.

This is not a generative LLM. It is a candidate compact encoder for a separate 60-intent Russian NLU experiment. If the experiment succeeds, its encoder weights could later be frozen as a Russian-language representation backbone for the eight-class N1 classifier, while the N1 head is trained only on genuine reviewed CORE examples. A quantized ONNX/WebGPU deployment must be measured on the target iPhone before any runtime decision.

### Decision

- Use the strict-filtered MASSIVE ru-RU train/validation partitions only for a separate auxiliary Russian NLU experiment.
- Keep the official ru-RU test split sealed for one final external intent-classification evaluation; do not use it for tuning.
- Compare the 29.4M RuBERT-tiny2 encoder against the current Qwen2.5-0.5B and existing small-model candidates on the same auxiliary task.
- Do not map the 60 MASSIVE intents to the eight CORE task labels.
- Do not promote MASSIVE rows into the primary N1 reviewed-data gate; source timestamps are unavailable and the task taxonomy is different.
- A machine-readable manifest is stored at research/massive_ru_aux_manifest.json; the strict filter is scripts/prepare_massive_ru_aux.py.

This provides a credible Russian-language foundation experiment, but it does not remove the need for independently reviewed NEURO CORE examples across all eight tasks.
