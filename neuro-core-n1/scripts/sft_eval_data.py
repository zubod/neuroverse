"""Strict evaluation-input validation for N1 causal-LM generation."""
import json
import re
from datetime import datetime
from pathlib import Path

from validate_data import TASKS, strict_json_loads

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _valid_timestamp(value):
    if not isinstance(value, str):
        return False
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return parsed.tzinfo is not None and parsed.utcoffset() is not None


def load_eval_rows(path, allow_unreviewed_smoke=False, allow_ai_reviewed=False):
    rows = []
    seen = set()
    seen_candidate_ids = set()
    seen_trace_ids = set()
    review_eligible = True
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = strict_json_loads(line)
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
        source_group_id = None
        if status == "ai_reviewed":
            review_eligible = False
            if not allow_ai_reviewed:
                raise ValueError(f"{path}:{line_no}: AI-reviewed evaluation requires explicit --allow-ai-reviewed opt-in")
            if synthetic is not True:
                raise ValueError(f"{path}:{line_no}: AI-reviewed evaluation rows must set synthetic=true")
            review = row.get("review")
            required = ("reviewer", "reviewed_at", "rationale", "source_reference", "source_type")
            if not isinstance(review, dict) or any(
                not isinstance(review.get(key), str) or not review[key].strip()
                for key in required
            ):
                raise ValueError(f"{path}:{line_no}: AI-reviewed evaluation requires a complete audit record")
            if review.get("reviewer_type") != "ai" or review.get("reviewer") != "OpenAI-ChatGPT":
                raise ValueError(f"{path}:{line_no}: AI reviewer identity must be explicit")
            if review.get("source_type") != "ai_authored" or row.get("source_type") != "ai_authored":
                raise ValueError(f"{path}:{line_no}: AI-reviewed evaluation must declare ai_authored source")
            if row.get("source_reference") != review.get("source_reference"):
                raise ValueError(f"{path}:{line_no}: AI evaluation source reference mismatch")
            if not _valid_timestamp(review["reviewed_at"]):
                raise ValueError(f"{path}:{line_no}: AI review timestamp must be timezone-aware ISO-8601")
            if len(review["rationale"].strip()) < 30:
                raise ValueError(f"{path}:{line_no}: AI review rationale must contain at least 30 characters")
            source_group_id = row.get("source_group_id")
            if not isinstance(source_group_id, str) or not source_group_id.strip():
                raise ValueError(f"{path}:{line_no}: AI-reviewed evaluation requires source_group_id")
        elif synthetic is True or status != "reviewed":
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
            if len(review["rationale"].strip()) < 30:
                raise ValueError(f"{path}:{line_no}: review rationale must contain at least 30 characters")
            if "@" in review["reviewer"] or len(review["reviewer"].strip()) < 2:
                raise ValueError(f"{path}:{line_no}: reviewer must be a non-identifying pseudonym")
            row_source_type = row.get("source_type")
            row_source_reference = row.get("source_reference")
            if row_source_type != review["source_type"]:
                raise ValueError(f"{path}:{line_no}: row source_type must match review source_type")
            if not isinstance(row_source_reference, str) or row_source_reference != review["source_reference"]:
                raise ValueError(f"{path}:{line_no}: row source_reference must match review source_reference")
            source_group_id = row.get("source_group_id") or row_source_reference
            if not isinstance(source_group_id, str) or not source_group_id.strip():
                raise ValueError(f"{path}:{line_no}: reviewed row requires source_group_id")
            if row_source_type == "observed_telemetry":
                if not SHA256_RE.fullmatch(source_group_id):
                    raise ValueError(f"{path}:{line_no}: observed telemetry source_group_id must be SHA-256")
                if not re.search(r"sha256:[0-9a-f]{64}(?![0-9a-f])", row_source_reference):
                    raise ValueError(f"{path}:{line_no}: observed telemetry source_reference must bind to report SHA-256")
                for field in ("candidate_id", "source_trace_id"):
                    value = row.get(field)
                    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
                        raise ValueError(f"{path}:{line_no}: observed telemetry requires SHA-256 {field}")
                if type(row.get("cycle")) is not int or row["cycle"] < 0:
                    raise ValueError(f"{path}:{line_no}: observed telemetry requires a non-negative cycle")
                if not user_input.startswith("Телеметрия NEURO CORE:\n"):
                    raise ValueError(f"{path}:{line_no}: observed telemetry input must be a pre-decision telemetry snapshot")
                if row["candidate_id"] in seen_candidate_ids:
                    raise ValueError(f"{path}:{line_no}: duplicate evaluation candidate_id")
                trace_key = (source_group_id, row["source_trace_id"])
                if trace_key in seen_trace_ids:
                    raise ValueError(f"{path}:{line_no}: duplicate evaluation trace in source group")
                seen_candidate_ids.add(row["candidate_id"])
                seen_trace_ids.add(trace_key)
            if review.get("reviewer_type") != "human":
                raise ValueError(f"{path}:{line_no}: reviewed evaluation requires reviewer_type=human; AI expert review is not human review")
        if status != "reviewed":
            source_group_id = row.get("source_group_id")
            if source_group_id is not None and (not isinstance(source_group_id, str) or not source_group_id.strip()):
                raise ValueError(f"{path}:{line_no}: source_group_id must be non-empty text or null")
        rows.append({"input": user_input, "expected": task, "forbidden": forbidden,
                     "source_group_id": source_group_id})
    if not rows:
        raise ValueError(f"{path}: evaluation dataset is empty")
    return rows, review_eligible



def quality_claim_eligible(
    reviewed,
    case_count,
    class_counts,
    resolved_model_revision,
    training_reviewed=False,
    training_model_revision=None,
    training_source_groups=None,
    evaluation_source_groups=None,
    evaluation_groups_by_class=None,
    training_groups_by_class=None,
):
    """Apply release thresholds, including independent source-group separation."""
    if not isinstance(training_source_groups, (list, tuple, set)):
        return False
    if not isinstance(evaluation_source_groups, (list, tuple, set)):
        return False
    if not isinstance(evaluation_groups_by_class, dict) or not isinstance(training_groups_by_class, dict):
        return False
    train_groups = {item for item in training_source_groups if isinstance(item, str) and item.strip()}
    eval_groups = {item for item in evaluation_source_groups if isinstance(item, str) and item.strip()}
    if len(train_groups) != len(training_source_groups) or len(eval_groups) != len(evaluation_source_groups):
        return False
    def covers_groups(group_map, allowed_groups, minimum):
        for task in TASKS:
            values = group_map.get(task)
            if not isinstance(values, (list, tuple, set)):
                return False
            if any(not isinstance(item, str) or item not in allowed_groups for item in values):
                return False
            if len(set(values)) < minimum:
                return False
        return True

    groups_valid = (
        len(train_groups) >= 2
        and len(eval_groups) >= 10
        and not (train_groups & eval_groups)
        and covers_groups(training_groups_by_class, train_groups, 2)
        and covers_groups(evaluation_groups_by_class, eval_groups, 2)
    )
    return (
        reviewed is True
        and training_reviewed is True
        and case_count >= 200
        and all(class_counts.get(task, 0) >= 10 for task in TASKS)
        and groups_valid
        and isinstance(resolved_model_revision, str)
        and bool(resolved_model_revision.strip())
        and isinstance(training_model_revision, str)
        and bool(training_model_revision.strip())
        and training_model_revision == resolved_model_revision
    )
