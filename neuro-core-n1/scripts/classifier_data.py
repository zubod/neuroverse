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
    return True


def reject_unreviewed_training_row(row):
    """Reject synthetic/pending rows and 'reviewed' claims without an audit trail.

    Legacy rows with no provenance fields remain usable only for the historical
    seed smoke set. A row explicitly marked reviewed must carry a human review
    record; the code never creates or upgrades that record automatically.
    """
    if not isinstance(row, dict):
        raise ValueError("training row must be an object")
    status = row.get("review_status")
    if row.get("synthetic") is True or (status is not None and status != "reviewed"):
        raise ValueError("synthetic or pending-review data cannot be used for classifier training")
    if status == "reviewed":
        review = row.get("review")
        required = ("reviewer", "reviewed_at", "rationale", "source_reference")
        if not isinstance(review, dict) or any(
            not isinstance(review.get(key), str) or not review[key].strip()
            for key in required
        ):
            raise ValueError("reviewed row requires reviewer, reviewed_at, rationale, and source_reference")
        if not _valid_iso_timestamp(review["reviewed_at"]):
            raise ValueError("reviewed_at must be an ISO-8601 timestamp")
