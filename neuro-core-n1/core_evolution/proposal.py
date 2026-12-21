"""Dependency-free validator for the CORE EVOLUTION proposal JSON Schema subset.

This validates proposal data only. It never executes, approves, or activates a capability.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

DEFAULT_SCHEMA = Path(__file__).resolve().parents[1] / "schemas" / "evolution_proposal.schema.json"


class ProposalValidationError(ValueError):
    """Proposal data does not satisfy the checked-in JSON Schema."""


def _json_equal(left: Any, right: Any) -> bool:
    if type(left) is bool or type(right) is bool:
        return type(left) is bool and type(right) is bool and left is right
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[key], right[key]) for key in left)
    return left == right


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return type(value) is bool
    if expected == "integer":
        return type(value) is int
    if expected == "number":
        return type(value) is int or (type(value) is float and math.isfinite(value))
    if expected == "null":
        return value is None
    return False


def _validate(value: Any, schema: dict[str, Any], path: str, errors: list[str]) -> None:
    expected = schema.get("type")
    if expected is not None:
        allowed = expected if isinstance(expected, list) else [expected]
        if not any(_matches_type(value, item) for item in allowed):
            errors.append(f"{path}: expected type {'|'.join(allowed)}")
            return

    if "const" in schema and not _json_equal(value, schema["const"]):
        errors.append(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and not any(_json_equal(value, item) for item in schema["enum"]):
        errors.append(f"{path}: value is not in the allowed enum")

    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            errors.append(f"{path}: shorter than minLength")
        if len(value) > schema.get("maxLength", math.inf):
            errors.append(f"{path}: longer than maxLength")
        pattern = schema.get("pattern")
        if pattern is not None and re.fullmatch(pattern, value) is None:
            errors.append(f"{path}: does not match required pattern")

    if type(value) is int or (type(value) is float and math.isfinite(value)):
        if value < schema.get("minimum", -math.inf):
            errors.append(f"{path}: below minimum")
        if value > schema.get("maximum", math.inf):
            errors.append(f"{path}: above maximum")

    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            errors.append(f"{path}: fewer than minItems")
        if len(value) > schema.get("maxItems", math.inf):
            errors.append(f"{path}: more than maxItems")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                _validate(item, item_schema, f"{path}[{index}]", errors)

    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required property {key!r}")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in properties:
                    errors.append(f"{path}: unexpected property {key!r}")
        for key, child in properties.items():
            if key in value:
                _validate(value[key], child, f"{path}.{key}", errors)


def _check_supported_schema(schema: Any, path: str = "$schema") -> None:
    supported = {
        "$schema", "$id", "title", "description", "type", "additionalProperties",
        "required", "properties", "const", "enum", "pattern", "minLength",
        "maxLength", "minItems", "maxItems", "items", "minimum", "maximum",
    }
    if not isinstance(schema, dict):
        raise ProposalValidationError(f"{path}: schema node must be an object")
    unsupported = set(schema) - supported
    if unsupported:
        raise ProposalValidationError(
            f"{path}: unsupported JSON Schema keywords: {', '.join(sorted(unsupported))}"
        )
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        raise ProposalValidationError(f"{path}.properties must be an object")
    for key, child in properties.items():
        _check_supported_schema(child, f"{path}.properties.{key}")
    if "items" in schema:
        _check_supported_schema(schema["items"], f"{path}.items")


def load_schema(schema_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(schema_path) if schema_path is not None else DEFAULT_SCHEMA
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProposalValidationError(f"cannot load proposal schema: {exc}") from exc
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ProposalValidationError("proposal schema root must be an object schema")
    _check_supported_schema(schema)
    return schema


def _validate_semantics(proposal: Any, errors: list[str]) -> None:
    if not isinstance(proposal, dict):
        return
    for field in ("capability_name", "purpose"):
        value = proposal.get(field)
        if isinstance(value, str) and not value.strip():
            errors.append(f"$.{field}: must not be blank")
    for field in ("inputs", "outputs", "success_metrics"):
        rows = proposal.get(field)
        if not isinstance(rows, list):
            continue
        names = [row.get("name" if field != "success_metrics" else "metric")
                 for row in rows if isinstance(row, dict)]
        if all(isinstance(name, str) for name in names) and len(names) != len(set(names)):
            errors.append(f"$.{field}: names must be unique")
    metrics = proposal.get("success_metrics")
    if isinstance(metrics, list):
        for index, metric in enumerate(metrics):
            if not isinstance(metric, dict):
                continue
            target = metric.get("target")
            if type(target) is not int and (type(target) is not float or not math.isfinite(target)):
                errors.append(f"$.success_metrics[{index}].target: must be a finite number")
            if metric.get("comparison") == "must_be_zero" and target != 0:
                errors.append(f"$.success_metrics[{index}].target: must_be_zero target must be 0")


def validate_proposal(proposal: Any, schema_path: str | Path | None = None) -> None:
    """Raise ProposalValidationError unless proposal satisfies the checked-in schema."""
    schema = load_schema(schema_path)
    errors: list[str] = []
    _validate(proposal, schema, "$", errors)
    _validate_semantics(proposal, errors)
    if errors:
        raise ProposalValidationError("; ".join(errors))


def load_proposal(path: str | Path, schema_path: str | Path | None = None) -> dict[str, Any]:
    """Load strict JSON (reject duplicate keys and NaN/Infinity) and validate it."""
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ProposalValidationError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_constant(value: str) -> None:
        raise ProposalValidationError(f"non-standard JSON constant: {value}")

    try:
        proposal = json.loads(
            Path(path).read_text(encoding="utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ProposalValidationError(f"cannot load proposal JSON: {exc}") from exc
    validate_proposal(proposal, schema_path)
    return proposal
