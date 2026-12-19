"""Dependency-free checks for reviewed classifier training data."""
from collections import Counter


def validate_class_coverage(examples, labels, minimum_per_class=2):
    """Require every configured task to have enough reviewed examples.

    The stratified split reserves validation rows, so every label must occur at
    least twice to remain represented in both train and validation partitions.
    """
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
    missing = {
        label: counts.get(label, 0)
        for label in labels
        if counts.get(label, 0) < minimum_per_class
    }
    if missing:
        detail = ", ".join(f"{label}={count}" for label, count in missing.items())
        raise ValueError(
            f"insufficient reviewed examples per class (need >= {minimum_per_class}): {detail}"
        )
    return dict(counts)
