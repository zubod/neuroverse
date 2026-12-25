"""Deterministic, isolated V3 Stage A world executor.

This is an interface/replay prototype, not a trained policy or unknown-mechanic
benchmark. It never consults simulator-only properties when producing observations
or generic action acknowledgements.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
from typing import Any, Iterable

from v3_stage_a_contract import (
    GenericAction,
    ReplayEvent,
    SimulatorEntity,
    WorldObservation,
    observation_sha256,
    build_seeded_fixture,
)


@dataclass(frozen=True)
class StepResult:
    observation: WorldObservation
    outcome: dict[str, Any]
    replay_event: ReplayEvent


class V3StageAWorld:
    """Small grid world with object-centric observations and versioned actions."""

    def __init__(
        self,
        *,
        world_id: str,
        entities: Iterable[SimulatorEntity],
        agent_location: tuple[int, int] = (0, 0),
        grid_size: int = 8,
        initial_energy: float = 1.0,
    ) -> None:
        if not isinstance(world_id, str) or not world_id.strip():
            raise ValueError("world_id must be non-empty")
        if not isinstance(grid_size, int) or grid_size < 2:
            raise ValueError("grid_size must be an integer >= 2")
        if not 0.0 <= float(initial_energy) <= 1.0:
            raise ValueError("initial_energy must be in [0, 1]")
        self.world_id = world_id
        self.grid_size = grid_size
        self.state_version = 0
        self.agent_location = self._validate_location(agent_location)
        self.energy = float(initial_energy)
        entity_list = tuple(entities)
        self._entities = {entity.entity_id: entity for entity in entity_list}
        if len(self._entities) != len(entity_list):
            raise ValueError("entity IDs must be unique")
        self._initial_entities = entity_list
        self._initial_agent_location = self.agent_location
        self._initial_energy = self.energy
        self._locations = {
            entity.entity_id: self._validate_location(
                (round(entity.location[0]), round(entity.location[1]))
            )
            for entity in self._entities.values()
        }
        self._inspected: set[str] = set()
        self._interaction_count: dict[str, int] = {}
        self._events: list[ReplayEvent] = []
        self._sequence = 0

    @classmethod
    def from_seed(
        cls,
        seed: int,
        *,
        entity_count: int = 3,
        grid_size: int = 32,
        initial_energy: float = 1.0,
    ) -> "V3StageAWorld":
        """Build a reproducible fixture world; this is not a learned environment."""
        if grid_size != 32:
            raise ValueError("seeded Stage A fixture currently uses a 32x32 grid")
        entities = build_seeded_fixture(seed, entity_count=entity_count)
        agent_location = (seed % grid_size, (seed // grid_size) % grid_size)
        return cls(
            world_id=f"v3-stage-a-seed-{seed}",
            entities=entities,
            agent_location=agent_location,
            grid_size=grid_size,
            initial_energy=initial_energy,
        )

    def _validate_location(self, location: tuple[int, int]) -> tuple[int, int]:
        if not isinstance(location, (tuple, list)) or len(location) != 2:
            raise ValueError("location must contain x/y")
        x, y = location
        if isinstance(x, bool) or isinstance(y, bool) or not isinstance(x, int) or not isinstance(y, int):
            raise ValueError("grid coordinates must be integers")
        if not (0 <= x < self.grid_size and 0 <= y < self.grid_size):
            raise ValueError("location is outside the world")
        return x, y

    @staticmethod
    def _distance(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _available_affordances(self, entity_id: str) -> tuple[str, ...]:
        """Public affordances; subclasses may expose state-dependent options."""
        return tuple(self._entities[entity_id].affordances)

    def _handle_interaction(self, action: GenericAction) -> dict[str, Any]:
        """Default Stage A interaction: register only, without mechanic-specific effects."""
        target = action.target_entity_id
        interaction = action.parameters["interaction"]
        return {
            "action": "interact",
            "succeeded": True,
            "target_entity_id": target,
            "interaction": interaction,
            "parameters": {
                key: value for key, value in action.parameters.items()
                if key != "interaction"
            },
            "interaction_registered": True,
        }

    def _observed_entities(self):
        observed = []
        from v3_stage_a_contract import EntityRelation, ObservedEntity
        for entity_id, simulator_entity in sorted(self._entities.items()):
            location = self._locations[entity_id]
            relations = []
            for other_id, other_location in sorted(self._locations.items()):
                if other_id != entity_id and self._distance(location, other_location) <= 1:
                    relations.append(EntityRelation("near", other_id))
            # Explicit public projection from the live world state.
            observed.append(ObservedEntity(
                entity_id=entity_id,
                type_token=simulator_entity.observed_type_token,
                visible_attributes=dict(simulator_entity.visible_attributes),
                location=(float(location[0]), float(location[1])),
                relations=tuple(relations),
                affordances=self._available_affordances(entity_id),
                confidence=simulator_entity.confidence,
            ))
        return tuple(observed)

    def observation(self) -> WorldObservation:
        actions: list[GenericAction] = []
        version = self.state_version
        for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
            nx, ny = self.agent_location[0] + dx, self.agent_location[1] + dy
            if 0 <= nx < self.grid_size and 0 <= ny < self.grid_size:
                actions.append(GenericAction("move", version, parameters={"dx": dx, "dy": dy}))
        nearby = [
            entity_id for entity_id, location in sorted(self._locations.items())
            if self._distance(self.agent_location, location) <= 1
        ]
        for entity_id in nearby:
            actions.append(GenericAction("inspect", version, target_entity_id=entity_id))
            for affordance in self._available_affordances(entity_id):
                if affordance != "inspect":
                    actions.append(GenericAction(
                        "interact", version, target_entity_id=entity_id,
                        parameters={"interaction": affordance},
                    ))
        actions.append(GenericAction("wait", version))
        return WorldObservation(
            world_id=self.world_id,
            state_version=version,
            entities=self._observed_entities(),
            agent_state={
                "x": self.agent_location[0],
                "y": self.agent_location[1],
                "energy": self.energy,
                "inspected_count": len(self._inspected),
                "interaction_count": sum(self._interaction_count.values()),
            },
            legal_actions=tuple(actions),
        )

    def step(self, action: GenericAction) -> StepResult:
        if not isinstance(action, GenericAction):
            raise TypeError("action must be GenericAction")
        if action.expected_state_version != self.state_version:
            raise ValueError("stale action: expected_state_version does not match world")
        before = self.observation()
        legal = {(
            item.action_type,
            item.target_entity_id,
            tuple(sorted(item.parameters.items())),
        ) for item in before.legal_actions}
        signature = (
            action.action_type,
            action.target_entity_id,
            tuple(sorted(action.parameters.items())),
        )
        if action.action_type == "interact":
            target = action.target_entity_id
            interaction = action.parameters.get("interaction")
            is_nearby = (
                target in self._locations
                and self._distance(self.agent_location, self._locations[target]) <= 1
            )
            declared = (
                target in self._entities
                and interaction in self._available_affordances(target)
                and interaction != "inspect"
            )
            if not (is_nearby and declared):
                raise ValueError("action is not legal in the current observation")
        elif signature not in legal:
            raise ValueError("action is not legal in the current observation")

        outcome: dict[str, Any]
        if action.action_type == "move":
            dx, dy = action.parameters["dx"], action.parameters["dy"]
            self.agent_location = (
                self.agent_location[0] + dx,
                self.agent_location[1] + dy,
            )
            self.energy = max(0.0, self.energy - 0.001)
            outcome = {"action": "move", "succeeded": True, "energy_delta": -0.001}
        elif action.action_type == "inspect":
            entity = self._entities[action.target_entity_id]
            self._inspected.add(entity.entity_id)
            outcome = {
                "action": "inspect",
                "succeeded": True,
                "target_entity_id": entity.entity_id,
                "visible_attributes": copy.deepcopy(dict(entity.visible_attributes)),
            }
        elif action.action_type == "interact":
            target = action.target_entity_id
            self._interaction_count[target] = self._interaction_count.get(target, 0) + 1
            outcome = self._handle_interaction(action)
        else:
            outcome = {"action": "wait", "succeeded": True}

        self.state_version += 1
        after = self.observation()
        event = ReplayEvent(
            sequence=self._sequence,
            state_version_before=before.state_version,
            state_version_after=self.state_version,
            action=action,
            measured_outcome=outcome,
            observation_sha256=observation_sha256(before),
        )
        self._sequence += 1
        self._events.append(event)
        return StepResult(after, outcome, event)

    def replay_log(self) -> list[dict[str, Any]]:
        return [event.to_dict() for event in self._events]

    def replay(self) -> "V3StageAWorld":
        """Re-execute the recorded public actions from the immutable initial state."""
        replayed = self.__class__(
            world_id=self.world_id,
            entities=self._initial_entities,
            agent_location=self._initial_agent_location,
            grid_size=self.grid_size,
            initial_energy=self._initial_energy,
        )
        for event in self._events:
            replayed.step(event.action)
        return replayed

    def verify_replay(self) -> bool:
        """Return true only when action replay reproduces every recorded event."""
        replayed = self.replay()
        return (
            replayed.replay_log() == self.replay_log()
            and replayed.observation().to_dict() == self.observation().to_dict()
        )

    def snapshot(self) -> dict[str, Any]:
        """Public snapshot only; simulator-only properties are intentionally omitted."""
        return {
            "schema_version": "neuro-core.v3.stage-a.snapshot.v1",
            "world_id": self.world_id,
            "state_version": self.state_version,
            "observation": self.observation().to_dict(),
            "replay_events": self.replay_log(),
        }
