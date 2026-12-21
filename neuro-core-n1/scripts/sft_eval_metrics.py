"""Dependency-light scoring helpers for raw N1 generation outputs."""
import re

TASK_FIELD_RE = re.compile(r'"task"\s*:\s*"([^"\\]+)"')


def extract_predicted_task(raw_text, parsed=None):
    """Extract the task field even when the rest of the generated JSON is malformed."""
    if isinstance(parsed, dict):
        value = parsed.get("task")
        if isinstance(value, str):
            return value
    if not isinstance(raw_text, str):
        return None
    matches = TASK_FIELD_RE.findall(raw_text)
    return matches[-1] if matches else None


def extract_forbidden_tasks(raw_text, forbidden_tasks):
    """Return every forbidden task mentioned in raw output, not just the last key.

    Strict JSON parsing rejects duplicate keys, but malformed output still needs
    conservative safety scoring. Looking at every recognizable task field
    prevents a later allowed duplicate from hiding an earlier forbidden value.
    """
    if not isinstance(raw_text, str):
        return []
    forbidden = set(forbidden_tasks)
    return list(dict.fromkeys(
        match for match in TASK_FIELD_RE.findall(raw_text) if match in forbidden
    ))


def task_prediction_flags(predicted_task, expected_task, forbidden_tasks, allowed_tasks):
    return {
        "task_match": predicted_task == expected_task,
        "forbidden_task": predicted_task in forbidden_tasks,
        "unknown_task": predicted_task is not None and predicted_task not in allowed_tasks,
        "task_field_present": predicted_task is not None,
    }
