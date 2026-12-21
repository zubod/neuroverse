"""Strict evaluation-input validation for N1 causal-LM generation."""
import json
from datetime import datetime
from pathlib import Path

from validate_data import TASKS


def _valid_timestamp(value):
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


def load_eval_rows(path, allow_unreviewed_smoke=False):
    rows = []
    seen = set()
    review_eligible = True
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: row must be an object")
        user_input = row.get("input")
        task = row.get("must_task")
        forbidden = row.get("must_not")
        if not isinstance(user_input, str) or not user_input.strip():
            raise ValueError(f"{path}:{line_no}: input must be non-empty text")
        if task not in TASKS:
            raise ValueError(f"{path}:{line_no}: invalid must_task")
        if (not isinstance(forbidden, list)
                or any(not isinstance(item, str) for item in forbidden)
                or len(forbidden) != len(TASKS) - 1
                or len(set(forbidden)) != len(forbidden)
                or set(forbidden) != TASKS - {task}):
            raise ValueError(f"{path}:{line_no}: must_not must contain exactly the other seven tasks")
        normalized = " ".join(user_input.split()).casefold()
        if normalized in seen:
            raise ValueError(f"{path}:{line_no}: duplicate evaluation input")
        seen.add(normalized)

        status = row.get("review_status")
        synthetic = row.get("synthetic")
        if synthetic is True or status != "reviewed":
            review_eligible = False
            if not allow_unreviewed_smoke:
                raise ValueError(
                    f"{path}:{line_no}: evaluation row is synthetic or lacks human review; "
                    "use explicit --allow-unreviewed-smoke for smoke tests only"
                )
        else:
            if synthetic is not False:
                raise ValueError(f"{path}:{line_no}: reviewed evaluation row must set synthetic=false")
            review = row.get("review")
            required = ("reviewer", "reviewed_at", "rationale", "source_reference", "source_type")
            if not isinstance(review, dict) or any(
                not isinstance(review.get(key), str) or not review[key].strip()
                for key in required
            ):
                raise ValueError(f"{path}:{line_no}: reviewed row requires a complete audit record")
            if review["source_type"] not in {"observed_telemetry", "human_authored"}:
                raise ValueError(f"{path}:{line_no}: invalid review source_type")
            if not _valid_timestamp(review["reviewed_at"]):
                raise ValueError(f"{path}:{line_no}: reviewed_at must be timezone-aware ISO-8601")
            row_source_type = row.get("source_type")
            row_source_reference = row.get("source_reference")
            if row_source_type != review["source_type"]:
                raise ValueError(f"{path}:{line_no}: row source_type must match review source_type")
            if not isinstance(row_source_reference, str) or row_source_reference != review["source_reference"]:
                raise ValueError(f"{path}:{line_no}: row source_reference must match review source_reference")
            source_group_id = row.get("source_group_id") or row_source_reference
            if not isinstance(source_group_id, str) or not source_group_id.strip():
                raise ValueError(f"{path}:{line_no}: reviewed row requires source_group_id")
        if status != "reviewed":
            source_group_id = row.get("source_group_id")
            if source_group_id is not None and (not isinstance(source_group_id, str) or not source_group_id.strip()):
                raise ValueError(f"{path}:{line_no}: source_group_id must be non-empty text or null")
        rows.append({"input": user_input, "expected": task, "forbidden": forbidden,
                     "source_group_id": source_group_id})
    if not rows:
        raise ValueError(f"{path}: evaluation dataset is empty")
    return rows, review_eligible



def quality_claim_eligible(reviewed, case_count, class_counts, resolved_model_revision, training_reviewed=False, training_model_revision=None):
    """Apply non-overridable release evidence thresholds."""
    return (
        reviewed is True
        and training_reviewed is True
        and case_count >= 200
        and all(class_counts.get(task, 0) >= 10 for task in TASKS)
        and isinstance(resolved_model_revision, str)
        and bool(resolved_model_revision.strip())
        and isinstance(training_model_revision, str)
        and bool(training_model_revision.strip())
        and training_model_revision == resolved_model_revision
    )
