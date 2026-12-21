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

## Consequences for N1

1. The primary bottleneck remains the missing genuine, row-level human-reviewed NEURO CORE decisions and a separate blind reviewed evaluation set.
2. External data can support auxiliary robustness research, but cannot truthfully replace domain-specific reviewed labels.
3. No synthetic or model-generated labels are promoted to human-reviewed status.
4. No model training was run as part of this source audit.
5. The strict provenance gates remain unchanged.
