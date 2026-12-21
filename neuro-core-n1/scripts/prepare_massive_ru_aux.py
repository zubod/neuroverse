"""Prepare a strictly quality-filtered Russian MASSIVE auxiliary NLU corpus.

This output is separate from the NEURO CORE reviewed-data gate. It retains the
original 60-intent labels and external worker-judgment provenance, never maps
them to CORE's eight tasks, and never invents missing review timestamps.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

DATASET_ID = "Amazon MASSIVE"
DATASET_REVISION = "1.1"
SOURCE_ARCHIVE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
LICENSE = "CC-BY-4.0"
REQUIRED_JUDGMENT_FIELDS = {
    "worker_id", "intent_score", "slots_score", "grammar_score",
    "spelling_score", "language_identification",
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rows(path):
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line, object_pairs_hook=_unique_object)
                except (json.JSONDecodeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON row: {exc}") from exc
                yield row
        return
    # Accept only source JSONL, not Hugging Face's normalized Parquet export.
    # The upstream HF builder can fill a missing language_identification value
    # with "target"; that derived default is not an observed human judgment.
    # Raw JSONL preserves whether each judgment actually supplied the field.
    raise ValueError(
        f"unsupported input format: {path.suffix}; use original MASSIVE JSONL "
        "so missing judgment fields cannot be silently defaulted"
    )


def _valid_score(value, allowed):
    return type(value) is int and value in allowed


def quality_decision(row, min_judges=2):
    if not isinstance(row, dict):
        return False, "row_not_object", None
    if row.get("locale") != "ru-RU":
        return False, "wrong_locale", None
    partition = row.get("partition")
    if partition not in {"train", "dev", "validation", "test"}:
        return False, "invalid_partition", None
    if not isinstance(row.get("id"), (str, int)) or isinstance(row.get("id"), bool):
        return False, "missing_row_id", None
    if not isinstance(row.get("utt"), str) or not row["utt"].strip():
        return False, "missing_utterance", None
    if not isinstance(row.get("intent"), str) or not row["intent"].strip():
        return False, "missing_intent", None

    judgments = row.get("judgments")
    if not isinstance(judgments, list):
        return False, "missing_judgments", None
    valid = []
    for judgment in judgments:
        if not isinstance(judgment, dict) or not REQUIRED_JUDGMENT_FIELDS.issubset(judgment):
            return False, "malformed_judgment", None
        worker = judgment.get("worker_id")
        if not isinstance(worker, (str, int)) or isinstance(worker, bool) or not str(worker).strip():
            return False, "missing_judge_id", None
        if not _valid_score(judgment.get("intent_score"), {0, 1, 2}):
            return False, "invalid_intent_score", None
        if not _valid_score(judgment.get("slots_score"), {0, 1, 2}):
            return False, "invalid_slots_score", None
        if not _valid_score(judgment.get("grammar_score"), {0, 1, 2, 3, 4}):
            return False, "invalid_grammar_score", None
        if not _valid_score(judgment.get("spelling_score"), {0, 1, 2}):
            return False, "invalid_spelling_score", None
        if not isinstance(judgment.get("language_identification"), str):
            return False, "invalid_language_identification", None
        valid.append(judgment)

    reviewer_count = len({str(j["worker_id"]) for j in valid})
    if reviewer_count < min_judges:
        return False, "insufficient_distinct_judges", reviewer_count
    if any(j["intent_score"] != 1 for j in valid):
        return False, "intent_not_unanimously_exact", reviewer_count
    if any(j["slots_score"] not in {1, 2} for j in valid):
        return False, "slot_annotation_disagreement", reviewer_count
    if any(j["grammar_score"] < 3 for j in valid):
        return False, "grammar_below_threshold", reviewer_count
    if any(j["spelling_score"] != 2 for j in valid):
        return False, "spelling_below_threshold", reviewer_count
    if any(j["language_identification"] != "target" for j in valid):
        return False, "language_identification_not_target", reviewer_count
    return True, "accepted", reviewer_count


def make_aux_record(row, reviewer_count):
    partition = row["partition"]
    if partition == "dev":
        partition = "validation"
    row_id = str(row["id"])
    return {
        "schema": "neuro.core.external_nlu.v1",
        "source_dataset": DATASET_ID,
        "source_revision": DATASET_REVISION,
        "source_reference": f"{DATASET_ID}@{DATASET_REVISION}:ru-RU:{partition}:{row_id}",
        "license": LICENSE,
        "source_url": SOURCE_ARCHIVE_URL,
        "locale": "ru-RU",
        "partition": partition,
        "source_row_id": row_id,
        "text": row["utt"],
        "annotated_text": row.get("annot_utt"),
        "intent": row["intent"],
        "scenario": row.get("scenario"),
        "source_type": "external_expert_labeled",
        "human_judged": True,
        "distinct_judges": reviewer_count,
        "review_timestamp": None,
        "review_timestamp_provided": False,
        "review_status": "external_human_judged",
        "n1_eight_class_training_eligible": False,
        "auxiliary_scope": "Russian intent understanding only",
    }


def prepare(inputs, min_judges=2):
    accepted = {"train": [], "validation": [], "test": []}
    rejected = Counter()
    seen_ids = set()
    for path in inputs:
        for row in _read_rows(path):
            ok, reason, reviewer_count = quality_decision(row, min_judges=min_judges)
            if not ok:
                rejected[reason] += 1
                continue
            record = make_aux_record(row, reviewer_count)
            identity = (record["partition"], record["source_row_id"])
            if identity in seen_ids:
                rejected["duplicate_row_id"] += 1
                continue
            seen_ids.add(identity)
            accepted[record["partition"]].append(record)

    all_ids = {}
    for split, rows in accepted.items():
        for row in rows:
            source_id = row["source_row_id"]
            previous = all_ids.get(source_id)
            if previous is not None and previous != split:
                raise ValueError(f"source row appears in multiple splits: {source_id}")
            all_ids[source_id] = split

    summary = {
        "source_dataset": DATASET_ID,
        "source_revision": DATASET_REVISION,
        "source_archive_url": SOURCE_ARCHIVE_URL,
        "source_input_sha256": {str(Path(path)): _sha256_file(path) for path in inputs},
        "license": LICENSE,
        "quality_filter": "strict_unanimous_exact_intent_v1",
        "minimum_distinct_judges": min_judges,
        "accepted_by_split": {split: len(rows) for split, rows in accepted.items()},
        "accepted_by_intent": dict(sorted(Counter(
            row["intent"] for rows in accepted.values() for row in rows
        ).items())),
        "rejected_by_reason": dict(sorted(rejected.items())),
        "n1_eight_class_training_eligible": False,
        "review_timestamp": "not supplied by source; never inferred",
    }
    return accepted, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, help="Original source JSONL file; repeat per locale/split file")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-judges", type=int, default=2)
    args = parser.parse_args()
    if args.min_judges < 2:
        parser.error("--min-judges must be at least 2")
    accepted, summary = prepare(args.input, min_judges=args.min_judges)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for split, rows in accepted.items():
        (output / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
            encoding="utf-8",
        )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
