"""Versioned Stage A contracts for an isolated open-world NEURO CORE prototype.

This module deliberately does not implement training or alter Environment V2.
Simulator-only facts are kept on SimulatorEntity and are never serialized by
the observation/replay contract.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import random
from typing import Any, Mapping

_SCHEMA_VERSION = "neuro-core.v3.stage-a.observation.v1"
_PRIVATE_KEYS = {
    "hidden", "hidden_properties", "hidden_state", "true_type",
    "true_effect", "internal_state", "simulator_state",
}


def _token(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _is_private_key(key: str) -> bool:
    lowered = key.lower()
    return (
        key.startswith("_") or lowered in _PRIVATE_KEYS
        or lowered.startswith(("hidden_", "true_", "internal_", "simulator_"))
    )


def _json_value(value: Any, label: str) -> Any:
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite")
        return value
    if isinstance(value, Mapping):
        result = {}
        for key, nested in value.items():
            _token(key, f"{label} key")
            if _is_private_key(key):
                raise ValueError(f"{label} contains a reserved private key: {key}")
            result[key] = _json_value(nested, f"{label}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [_json_value(item, f"{label}[{index}]") for index, item in enumerate(value)]
    raise TypeError(f"{label} must contain JSON-compatible values")


def _json_map(values: Mapping[str, Any], label: str) -> dict[str, Any]:
    if not isinstance(values, Mapping):
        raise TypeError(f"{label} must be a mapping")
    result: dict[str, Any] = {}
    for key, value in values.items():
        _token(key, f"{label} key")
        if _is_private_key(key):
            raise ValueError(f"{label} contains a reserved private key: {key}")
        result[key] = _json_value(value, f"{label}.{key}")
    return result


def _scalar_map(values: Mapping[str, Any], label: str) -> dict[str, Any]:
    result = _json_map(values, label)
    for key, value in result.items():
        if isinstance(value, (dict, list)):
            raise TypeError(f"{label}.{key} must be a JSON scalar")
    return result


def _location(value: tuple[float, float]) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError("location must contain exactly two coordinates")
    x, y = float(value[0]), float(value[1])
    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("location coordinates must be finite")
    return x, y


@dataclass(frozen=True)
class EntityRelation:
    relation_type: str
    target_entity_id: str
    confidence: float = 1.0

    def __post_init__(self):
        _token(self.relation_type, "relation_type")
        _token(self.target_entity_id, "target_entity_id")
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("relation confidence must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation_type": self.relation_type,
            "target_entity_id": self.target_entity_id,
            "confidence": float(self.confidence),
        }


@dataclass(frozen=True)
class ObservedEntity:
    entity_id: str
    type_token: str
    visible_attributes: Mapping[str, Any]
    location: tuple[float, float]
    relations: tuple[EntityRelation, ...] = ()
    affordances: tuple[str, ...] = ()
    confidence: float = 1.0

    def __post_init__(self):
        _token(self.entity_id, "entity_id")
        _token(self.type_token, "type_token")
        object.__setattr__(self, "visible_attributes",
                           _scalar_map(self.visible_attributes, "visible_attributes"))
        object.__setattr__(self, "location", _location(self.location))
        object.__setattr__(self, "relations", tuple(self.relations))
        affordances = tuple(_token(x, "affordance") for x in self.affordances)
        if len(set(affordances)) != len(affordances):
            raise ValueError("affordances must be unique")
        object.__setattr__(self, "affordances", affordances)
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("entity confidence must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "type_token": self.type_token,
            "visible_attributes": dict(self.visible_attributes),
            "location": [self.location[0], self.location[1]],
            "relations": [relation.to_dict() for relation in self.relations],
            "affordances": list(self.affordances),
            "confidence": float(self.confidence),
        }


@dataclass(frozen=True)
class SimulatorEntity:
    """Trusted simulator record; hidden_properties are never part of observations."""
    entity_id: str
    true_type: str
    observed_type_token: str
    visible_attributes: Mapping[str, Any]
    hidden_properties: Mapping[str, Any]
    location: tuple[float, float]
    affordances: tuple[str, ...] = ("inspect", "interact")
    confidence: float = 1.0

    def __post_init__(self):
        _token(self.entity_id, "entity_id")
        _token(self.true_type, "true_type")
        _token(self.observed_type_token, "observed_type_token")
        visible = _scalar_map(self.visible_attributes, "visible_attributes")
        hidden = _scalar_map(self.hidden_properties, "hidden_properties")
        overlap = set(visible).intersection(hidden)
        if overlap:
            raise ValueError(f"visible/hidden attribute names overlap: {sorted(overlap)}")
        object.__setattr__(self, "visible_attributes", visible)
        object.__setattr__(self, "hidden_properties", hidden)
        object.__setattr__(self, "location", _location(self.location))
        object.__setattr__(self, "affordances",
                           tuple(_token(x, "affordance") for x in self.affordances))
        if not math.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("entity confidence must be in [0, 1]")

    def observe(self, relations: tuple[EntityRelation, ...] = ()) -> ObservedEntity:
        # Explicit field-by-field projection: never use asdict(self) here.
        return ObservedEntity(
            entity_id=self.entity_id,
            type_token=self.observed_type_token,
            visible_attributes=dict(self.visible_attributes),
            location=self.location,
            relations=relations,
            affordances=self.affordances,
            confidence=self.confidence,
        )


@dataclass(frozen=True)
class GenericAction:
    action_type: str
    expected_state_version: int
    target_entity_id: str | None = None
    parameters: Mapping[str, Any] | None = None

    def __post_init__(self):
        if self.action_type not in {"move", "inspect", "interact", "wait"}:
            raise ValueError("unsupported generic action_type")
        if not isinstance(self.expected_state_version, int) or self.expected_state_version < 0:
            raise ValueError("expected_state_version must be a non-negative integer")
        parameters = _scalar_map(self.parameters or {}, "action parameters")
        object.__setattr__(self, "parameters", parameters)
        if self.action_type == "move":
            if self.target_entity_id is not None or set(parameters) != {"dx", "dy"}:
                raise ValueError("move requires dx/dy and no target")
            dx, dy = parameters["dx"], parameters["dy"]
            if any(isinstance(v, bool) or not isinstance(v, int) or v not in (-1, 0, 1)
                   for v in (dx, dy)) or (dx == 0 and dy == 0):
                raise ValueError("move dx/dy must be a non-zero unit offset")
        elif self.action_type == "inspect":
            _token(self.target_entity_id or "", "inspect target_entity_id")
            if parameters:
                raise ValueError("inspect does not accept parameters")
        elif self.action_type == "interact":
            _token(self.target_entity_id or "", "interact target_entity_id")
            _token(parameters.get("interaction", ""), "interaction parameter")
        elif self.action_type == "wait":
            if self.target_entity_id is not None or parameters:
                raise ValueError("wait does not accept target or parameters")

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type,
            "expected_state_version": self.expected_state_version,
            "target_entity_id": self.target_entity_id,
            "parameters": dict(self.parameters),
        }


@dataclass(frozen=True)
class WorldObservation:
    world_id: str
    state_version: int
    entities: tuple[ObservedEntity, ...]
    agent_state: Mapping[str, Any]
    legal_actions: tuple[GenericAction, ...]

    def __post_init__(self):
        _token(self.world_id, "world_id")
        if not isinstance(self.state_version, int) or self.state_version < 0:
            raise ValueError("state_version must be a non-negative integer")
        entities = tuple(self.entities)
        ids = [entity.entity_id for entity in entities]
        if len(ids) != len(set(ids)):
            raise ValueError("entity_id values must be unique within a world")
        known_ids = set(ids)
        for entity in entities:
            for relation in entity.relations:
                if relation.target_entity_id not in known_ids:
                    raise ValueError("relation target must exist in the observed entity set")
        actions = tuple(self.legal_actions)
        if any(action.expected_state_version != self.state_version for action in actions):
            raise ValueError("legal action state version must match observation")
        object.__setattr__(self, "entities", entities)
        object.__setattr__(self, "agent_state",
                           _scalar_map(self.agent_state, "agent_state"))
        object.__setattr__(self, "legal_actions", actions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": _SCHEMA_VERSION,
            "world_id": self.world_id,
            "state_version": self.state_version,
            "entities": [entity.to_dict() for entity in self.entities],
            "agent_state": dict(self.agent_state),
            "legal_actions": [action.to_dict() for action in self.legal_actions],
        }


@dataclass(frozen=True)
class ReplayEvent:
    sequence: int
    state_version_before: int
    state_version_after: int
    action: GenericAction
    measured_outcome: Mapping[str, Any]
    observation_sha256: str

    def __post_init__(self):
        if min(self.sequence, self.state_version_before, self.state_version_after) < 0:
            raise ValueError("replay sequence/state versions must be non-negative")
        if self.state_version_after < self.state_version_before:
            raise ValueError("state version cannot move backwards")
        if self.action.expected_state_version != self.state_version_before:
            raise ValueError("action must target the event's starting state version")
        outcome = _json_map(self.measured_outcome, "measured_outcome")
        object.__setattr__(self, "measured_outcome", outcome)
        if (len(self.observation_sha256) != 64
                or any(ch not in "0123456789abcdef" for ch in self.observation_sha256)):
            raise ValueError("observation_sha256 must be a lowercase SHA-256 hex digest")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "state_version_before": self.state_version_before,
            "state_version_after": self.state_version_after,
            "action": self.action.to_dict(),
            "measured_outcome": dict(self.measured_outcome),
            "observation_sha256": self.observation_sha256,
        }


def build_seeded_fixture(seed: int, entity_count: int = 3) -> tuple[SimulatorEntity, ...]:
    """Create deterministic contract fixtures; not a trained or live world."""
    if not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if not isinstance(entity_count, int) or not 1 <= entity_count <= 100:
        raise ValueError("entity_count must be in [1, 100]")
    rng = random.Random(seed)
    appearances = ("amber", "blue", "mottled", "translucent")
    hidden_effects = ("beneficial", "harmful", "inert")
    entities = []
    for index in range(entity_count):
        entities.append(SimulatorEntity(
            entity_id=f"entity-{index:03d}",
            true_type=f"mechanic-{rng.randrange(4)}",
            observed_type_token="unclassified-object",
            visible_attributes={
                "appearance": rng.choice(appearances),
                "surface_hint": rng.choice(("smooth", "rough", "soft")),
            },
            hidden_properties={
                "effect": rng.choice(hidden_effects),
                "processing_cost": rng.randrange(1, 5),
            },
            location=(float(rng.randrange(32)), float(rng.randrange(32))),
        ))
    return tuple(entities)


def canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def observation_sha256(observation: WorldObservation) -> str:
    return hashlib.sha256(canonical_json(observation.to_dict()).encode("utf-8")).hexdigest()
