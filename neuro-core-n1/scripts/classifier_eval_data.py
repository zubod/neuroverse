"""Dependency-free validation for independent N1 evaluation inputs."""
import json
from pathlib import Path


def normalize_input(value):
    return " ".join(value.split()).casefold()


def load_eval_rows(path, labels):
    rows = []
    seen = set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: row must be an object")
        value = row.get("input")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path}:{line_no}: missing input")
        normalized = normalize_input(value)
        if normalized in seen:
            raise ValueError(f"{path}:{line_no}: duplicate evaluation input")
        seen.add(normalized)
        expected = row.get("must_task")
        if expected not in labels:
            raise ValueError(f"{path}:{line_no}: invalid must_task")
        forbidden = row.get("must_not", [])
        if not isinstance(forbidden, list) or any(
            not isinstance(item, str) or item not in labels for item in forbidden
        ):
            raise ValueError(f"{path}:{line_no}: invalid must_not list")
        if len(forbidden) != len(set(forbidden)):
            raise ValueError(f"{path}:{line_no}: duplicate must_not labels")
        if expected in forbidden:
            raise ValueError(f"{path}:{line_no}: must_task is also forbidden")
        rows.append({
            "messages": [
                {"role": "system", "content": (
                    "Ты NEURO CORE N1. Анализируй только переданную телеметрию. "
                    "Выбирай только разрешённую задачу. Не выдумывай измерения. "
                    "Верни один JSON n1.v1 без пояснений."
                )},
                {"role": "user", "content": value},
            ],
            "expected": expected,
            "forbidden": forbidden,
        })
    if not rows:
        raise ValueError(f"{path}: evaluation dataset is empty")
    return rows


def validate_train_eval_separation(training_inputs, evaluation_rows):
    training = {normalize_input(value) for value in training_inputs}
    overlap = sorted({
        normalize_input(row["messages"][1]["content"])
        for row in evaluation_rows
    } & training)
    if overlap:
        raise ValueError(
            f"train/evaluation exact input overlap: {len(overlap)} case(s)"
        )
    return 0


def validate_source_group_separation(training_examples, evaluation_rows, require=False):
    """Ensure report/session groups never appear in both train and held-out evaluation."""
    def collect(rows, field):
        groups = set()
        missing = 0
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"{field}[{index}] must be an object")
            group_id = row.get("source_group_id")
            if group_id is None:
                missing += 1
                continue
            if not isinstance(group_id, str) or not group_id.strip():
                raise ValueError(f"{field}[{index}].source_group_id must be non-empty text")
            groups.add(group_id)
        if require and missing:
            raise ValueError(f"{field} is missing source_group_id on {missing} row(s)")
        return groups, missing

    training_groups, training_missing = collect(training_examples, "training_examples")
    evaluation_groups, evaluation_missing = collect(evaluation_rows, "evaluation_rows")
    if require and (not training_groups or not evaluation_groups):
        raise ValueError("reviewed train/evaluation data requires independent source groups")
    overlap = training_groups & evaluation_groups
    if overlap:
        raise ValueError(
            f"train/evaluation source-group overlap: {len(overlap)} group(s)"
        )
    return {
        "train_source_group_count": len(training_groups),
        "evaluation_source_group_count": len(evaluation_groups),
        "overlap_count": 0,
        "training_rows_missing_group": training_missing,
        "evaluation_rows_missing_group": evaluation_missing,
        "verified": bool(training_groups and evaluation_groups and not overlap),
    }
