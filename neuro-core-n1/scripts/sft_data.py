"""Strict, dependency-light data loading for N1 causal-LM fine-tuning."""
import json
from pathlib import Path

from classifier_data import reject_unreviewed_training_row
from classifier_prompt import SYSTEM_PROMPT
from validate_data import strict_json_loads, validate_output


def load_rows(path, allow_legacy=False, allow_ai_reviewed=False):
    """Load contract-valid rows; synthetic/pending data is never trainable."""
    rows = []
    seen_inputs = set()
    seen_candidate_ids = set()
    seen_trace_ids = set()
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = strict_json_loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        reject_unreviewed_training_row(item, allow_legacy=allow_legacy, allow_ai_reviewed=allow_ai_reviewed)
        messages = item.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError(f"{path}:{line_no}: expected exactly system/user/assistant messages")
        if any(not isinstance(message, dict) for message in messages):
            raise ValueError(f"{path}:{line_no}: every message must be an object")
        if [message.get("role") for message in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"{path}:{line_no}: expected system/user/assistant order")
        if any(not isinstance(message.get("content"), str) or not message["content"].strip()
               for message in messages):
            raise ValueError(f"{path}:{line_no}: message content must be non-empty text")
        if messages[0]["content"] != SYSTEM_PROMPT:
            raise ValueError(f"{path}:{line_no}: unexpected system prompt")
        try:
            validate_output(messages[2]["content"])
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: invalid assistant target: {exc}") from exc
        task = strict_json_loads(messages[2]["content"])["task"]
        source_group_id = item.get("source_group_id") or item.get("source_reference")
        normalized_input = " ".join(messages[1]["content"].split()).casefold()
        if normalized_input in seen_inputs:
            raise ValueError(f"{path}:{line_no}: duplicate normalized training input")
        seen_inputs.add(normalized_input)
        candidate_id = item.get("candidate_id")
        if candidate_id is not None:
            if not isinstance(candidate_id, str) or not candidate_id.strip():
                raise ValueError(f"{path}:{line_no}: candidate_id must be non-empty text")
            if candidate_id in seen_candidate_ids:
                raise ValueError(f"{path}:{line_no}: duplicate candidate_id")
            seen_candidate_ids.add(candidate_id)
        if item.get("source_trace_id") is not None:
            trace_id = item["source_trace_id"]
            if not isinstance(trace_id, str) or not trace_id.strip():
                raise ValueError(f"{path}:{line_no}: source_trace_id must be non-empty text")
            trace_key = (source_group_id, trace_id)
            if trace_key in seen_trace_ids:
                raise ValueError(f"{path}:{line_no}: duplicate source trace in group")
            seen_trace_ids.add(trace_key)
        if not isinstance(source_group_id, str) or not source_group_id.strip():
            if allow_legacy and item.get("review_status") is None and item.get("synthetic") is not True:
                source_group_id = f"legacy-smoke-row-{line_no}"
            else:
                raise ValueError(f"{path}:{line_no}: reviewed row requires source_group_id or source_reference")
        rows.append({"messages": messages, "task": task, "source_group_id": source_group_id})
    if not rows:
        raise ValueError(f"No training examples found in {path}")
    return rows
