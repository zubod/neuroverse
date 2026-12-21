"""Dependency-free checks for reviewed classifier training data."""
import random
import re
from collections import Counter, defaultdict
from datetime import datetime

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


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


def reject_unreviewed_training_row(row, allow_legacy=False, allow_ai_reviewed=False):
    """Reject synthetic/pending rows and reviewed claims without an audit trail.

    Provenance-free historical seed rows are available only through an explicit
    smoke-test opt-in. This function never creates or upgrades review records.
    """
    if not isinstance(row, dict):
        raise ValueError("training row must be an object")
    status = row.get("review_status")
    if status == "ai_reviewed":
        if not allow_ai_reviewed:
            raise ValueError("AI-reviewed data requires explicit --allow-ai-reviewed opt-in")
        if row.get("synthetic") is not True:
            raise ValueError("AI-reviewed generated rows must explicitly set synthetic=true")
        review = row.get("review")
        required = ("reviewer", "reviewed_at", "rationale", "source_reference", "source_type")
        if not isinstance(review, dict) or any(
            not isinstance(review.get(key), str) or not review[key].strip()
            for key in required
        ):
            raise ValueError("AI-reviewed row requires a complete audit record")
        if review.get("reviewer_type") != "ai":
            raise ValueError("AI-reviewed row must explicitly set reviewer_type=ai")
        if review.get("reviewer") != "OpenAI-ChatGPT":
            raise ValueError("AI-reviewed row reviewer identity must be explicit and consistent")
        if review.get("source_type") != "ai_authored" or row.get("source_type") != "ai_authored":
            raise ValueError("AI-reviewed rows must declare source_type=ai_authored")
        if row.get("source_reference") != review.get("source_reference"):
            raise ValueError("AI-reviewed row source reference mismatch")
        if not _valid_iso_timestamp(review.get("reviewed_at")):
            raise ValueError("AI review timestamp must be timezone-aware ISO-8601")
        if len(review["rationale"].strip()) < 30:
            raise ValueError("AI review rationale must contain at least 30 characters")
        if not isinstance(row.get("source_group_id"), str) or not row["source_group_id"].strip():
            raise ValueError("AI-reviewed row requires a non-empty source_group_id")
        return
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
        if len(review["rationale"].strip()) < 30:
            raise ValueError("review rationale must contain at least 30 characters")
        if "@" in review["reviewer"] or len(review["reviewer"].strip()) < 2:
            raise ValueError("reviewer must be a non-identifying pseudonym, not an email address")
        if row_source_type == "observed_telemetry":
            for field in ("candidate_id", "source_group_id", "source_trace_id"):
                if not isinstance(row.get(field), str) or not SHA256_RE.fullmatch(row[field]):
                    raise ValueError(f"observed telemetry row requires SHA-256 {field}")
            if not re.search(r"sha256:[0-9a-f]{64}(?![0-9a-f])", row_source_reference):
                raise ValueError("observed telemetry source_reference must bind to a report SHA-256")
            if type(row.get("cycle")) is not int or row["cycle"] < 0:
                raise ValueError("observed telemetry row requires a non-negative integer cycle")
        if review.get("reviewer_type") != "human":
            raise ValueError("reviewed training row requires explicit reviewer_type=human; AI expert review is not human review")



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


def group_aware_split(examples, labels, validation_fraction=0.2, seed=17,
                      min_train_per_class=2, min_validation_per_class=1):
    """Split by independent source group; never place one report in both splits."""
    labels = list(labels)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("labels must be a non-empty sequence of unique values")
    if (isinstance(validation_fraction, bool)
            or not isinstance(validation_fraction, (int, float))
            or not 0 < validation_fraction < 1):
        raise ValueError("validation_fraction must be between 0 and 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    for value, name in ((min_train_per_class, "min_train_per_class"),
                        (min_validation_per_class, "min_validation_per_class")):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    groups = defaultdict(list)
    for index, row in enumerate(examples):
        if not isinstance(row, dict):
            raise ValueError(f"example {index} must be an object")
        task = row.get("task")
        if task not in labels:
            raise ValueError(f"example {index} has unknown task label: {task!r}")
        group_id = row.get("source_group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            raise ValueError(f"example {index} requires a non-empty source_group_id")
        groups[group_id].append(index)
    if len(groups) < 2:
        raise ValueError("group-held-out validation requires at least two distinct source groups")

    group_labels = {
        group_id: {examples[index]["task"] for index in indices}
        for group_id, indices in groups.items()
    }
    remaining_groups = {
        label: sum(label in values for values in group_labels.values())
        for label in labels
    }
    insufficient = {label: count for label, count in remaining_groups.items() if count < 2}
    if insufficient:
        detail = ", ".join(f"{label}={count} groups" for label, count in insufficient.items())
        raise ValueError(
            "each task must appear in at least two distinct source groups "
            f"for held-out validation: {detail}"
        )

    rng = random.Random(seed)
    group_order = list(groups)
    rng.shuffle(group_order)
    target_validation_size = max(1, round(len(examples) * validation_fraction))
    validation_groups = set()
    validation_size = 0
    uncovered = set(labels)

    while uncovered:
        candidates = [
            group_id for group_id in group_order
            if group_id not in validation_groups
            and group_labels[group_id] & uncovered
            and all(remaining_groups[label] > 1 for label in group_labels[group_id])
        ]
        if not candidates:
            missing = ", ".join(sorted(uncovered))
            raise ValueError(f"cannot build group-held-out validation coverage for: {missing}")
        candidates.sort(key=lambda group_id: (
            -len(group_labels[group_id] & uncovered),
            abs(target_validation_size - (validation_size + len(groups[group_id]))),
            -len(groups[group_id]),
            group_order.index(group_id),
        ))
        chosen = candidates[0]
        validation_groups.add(chosen)
        validation_size += len(groups[chosen])
        for label in group_labels[chosen]:
            remaining_groups[label] -= 1
        uncovered -= group_labels[chosen]

    while validation_size < target_validation_size:
        candidates = [
            group_id for group_id in group_order
            if group_id not in validation_groups
            and all(remaining_groups[label] > 1 for label in group_labels[group_id])
        ]
        if not candidates:
            break
        candidates.sort(key=lambda group_id: (
            abs(target_validation_size - (validation_size + len(groups[group_id]))),
            -len(group_labels[group_id]),
            group_order.index(group_id),
        ))
        chosen = candidates[0]
        if abs(target_validation_size - (validation_size + len(groups[chosen]))) >= abs(target_validation_size - validation_size):
            break
        validation_groups.add(chosen)
        validation_size += len(groups[chosen])
        for label in group_labels[chosen]:
            remaining_groups[label] -= 1

    train_indices = [
        index for group_id, indices in groups.items()
        if group_id not in validation_groups for index in indices
    ]
    validation_indices = [
        index for group_id, indices in groups.items()
        if group_id in validation_groups for index in indices
    ]
    train_counts = Counter(examples[index]["task"] for index in train_indices)
    validation_counts = Counter(examples[index]["task"] for index in validation_indices)
    missing_train = {label: train_counts.get(label, 0) for label in labels
                     if train_counts.get(label, 0) < min_train_per_class}
    missing_validation = {label: validation_counts.get(label, 0) for label in labels
                          if validation_counts.get(label, 0) < min_validation_per_class}
    if missing_train:
        raise ValueError(f"training split lacks minimum class support: {missing_train}")
    if missing_validation:
        raise ValueError(f"validation split lacks minimum class support: {missing_validation}")

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return train_indices, validation_indices
