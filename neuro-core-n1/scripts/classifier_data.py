"""Dependency-free checks for reviewed classifier training data."""
from collections import Counter
from datetime import datetime


def validate_class_coverage(examples, labels, minimum_per_class=2):
    """Require every configured task to have enough reviewed examples."""
    labels = list(labels)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("labels must be a non-empty sequence of unique values")
    if isinstance(minimum_per_class, bool) or not isinstance(minimum_per_class, int) or minimum_per_class < 1:
        raise ValueError("minimum_per_class must be a positive integer")
    counts = Counter()
    for index, row in enumerate(examples):
        if not isinstance(row, dict):
            raise ValueError(f"example {index} must be an object")
        label = row.get("task")
        if label not in labels:
            raise ValueError(f"example {index} has unknown task label: {label!r}")
        counts[label] += 1
    missing = {label: counts.get(label, 0) for label in labels if counts.get(label, 0) < minimum_per_class}
    if missing:
        detail = ", ".join(f"{label}={count}" for label, count in missing.items())
        raise ValueError(f"insufficient reviewed examples per class (need >= {minimum_per_class}): {detail}")
    return dict(counts)


def _valid_iso_timestamp(value):
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


def reject_unreviewed_training_row(row, allow_legacy=False):
    """Reject synthetic/pending rows and reviewed claims without an audit trail.

    Provenance-free historical seed rows are available only through an explicit
    smoke-test opt-in. This function never creates or upgrades review records.
    """
    if not isinstance(row, dict):
        raise ValueError("training row must be an object")
    status = row.get("review_status")
    if row.get("synthetic") is True or (status is not None and status != "reviewed"):
        raise ValueError("synthetic or pending-review data cannot be used for classifier training")
    if status is None and not allow_legacy:
        raise ValueError("training row lacks human review provenance; use explicit legacy smoke opt-in only for seed tests")
    if status == "reviewed":
        if row.get("synthetic") is not False:
            raise ValueError("reviewed row must explicitly set synthetic to false")
        review = row.get("review")
        required = ("reviewer", "reviewed_at", "rationale", "source_reference", "source_type")
        if not isinstance(review, dict) or any(
            not isinstance(review.get(key), str) or not review[key].strip()
            for key in required
        ):
            raise ValueError("reviewed row requires reviewer, reviewed_at, rationale, and source_reference")
        if review["source_type"] not in {"observed_telemetry", "human_authored"}:
            raise ValueError("review source_type must be observed_telemetry or human_authored")
        row_source_type = row.get("source_type")
        row_source_reference = row.get("source_reference")
        if row_source_type not in {"observed_telemetry", "human_authored"}:
            raise ValueError("reviewed row requires an explicit source_type")
        if row_source_type != review["source_type"]:
            raise ValueError("row source_type must match review source_type")
        if not isinstance(row_source_reference, str) or not row_source_reference.strip():
            raise ValueError("reviewed row requires a stable source_reference")
        if row_source_reference != review["source_reference"]:
            raise ValueError("row source_reference must match the reviewed source_reference")
        if not _valid_iso_timestamp(review["reviewed_at"]):
            raise ValueError("reviewed_at must be a timezone-aware ISO-8601 timestamp")



def validate_sequence_length(sequence_length, max_length):
    """Reject overlong prompts instead of silently removing task instructions."""
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    if isinstance(sequence_length, bool) or not isinstance(sequence_length, int) or sequence_length < 0:
        raise ValueError("sequence_length must be a non-negative integer")
    if sequence_length > max_length:
        raise ValueError(
            f"tokenized prompt length {sequence_length} exceeds max_length {max_length}; "
            "increase --max-length rather than truncating system or user instructions"
        )
