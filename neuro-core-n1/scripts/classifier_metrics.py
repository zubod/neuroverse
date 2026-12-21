"""Dependency-free classification metrics for the N1 task evaluator."""


def classification_metrics(expected, predicted, labels):
    """Return accuracy, top-level macro metrics, per-class scores and confusion matrix.

    Confusion-matrix rows are expected labels; columns are predicted labels.
    Macro scores include every configured label, even when support is zero.
    """
    labels = list(labels)
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("labels must be a non-empty sequence of unique values")
    if len(expected) != len(predicted) or not expected:
        raise ValueError("expected and predicted must be non-empty and equally sized")
    label_to_index = {label: index for index, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for actual, guess in zip(expected, predicted):
        if actual not in label_to_index:
            raise ValueError(f"unknown expected label: {actual!r}")
        if guess not in label_to_index:
            raise ValueError(f"unknown predicted label: {guess!r}")
        matrix[label_to_index[actual]][label_to_index[guess]] += 1

    per_class = {}
    precisions, recalls, f1_scores = [], [], []
    total_correct = sum(matrix[i][i] for i in range(len(labels)))
    for index, label in enumerate(labels):
        tp = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = sum(row[index] for row in matrix)
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted": predicted_count,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    class_count = len(labels)
    return {
        "task_accuracy": total_correct / len(expected),
        "macro_precision": sum(precisions) / class_count,
        "macro_recall": sum(recalls) / class_count,
        "macro_f1": sum(f1_scores) / class_count,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": labels,
            "rows_expected_columns_predicted": matrix,
        },
    }


def checkpoint_score(metrics):
    """Prefer balanced class performance; accuracy is only a tie-breaker."""
    if not isinstance(metrics, dict):
        raise ValueError("metrics must be a mapping")
    values = []
    for key in ("macro_f1", "task_accuracy"):
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a numeric score")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{key} must be between 0 and 1")
        values.append(float(value))
    return tuple(values)
