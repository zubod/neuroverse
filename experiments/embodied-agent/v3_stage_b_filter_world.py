"""Stage B: bounded unknown filter-mechanic experiment on the V3 contract.

The simulator contains hidden raw/processed effects and processing cost. The agent
receives only generic affordances and measured energy changes; hidden labels/values
never enter observations or replay outcomes.
"""
from __future__ import annotations

import math
from typing import Iterable, Any

from v3_stage_a_contract import GenericAction, SimulatorEntity
from v3_stage_a_world import V3StageAWorld


class V3StageBFilterWorld(V3StageAWorld):
    """One unfamiliar filterable resource with bounded, observable experiments."""

    REQUIRED_HIDDEN_FIELDS = ("raw_effect", "processed_effect", "processing_cost")

    def __init__(
        self,
        *,
        world_id: str,
        entities: Iterable[SimulatorEntity],
        agent_location: tuple[int, int] = (0, 0),
        grid_size: int = 32,
        initial_energy: float = 0.5,
    ) -> None:
        entity_list = tuple(entities)
        if len(entity_list) != 1:
            raise ValueError("Stage B filter experiment requires exactly one target entity")
        required_affordances = {"inspect", "sample_raw", "process", "sample_processed"}
        if not required_affordances.issubset(set(entity_list[0].affordances)):
            raise ValueError("filter entity must declare all Stage B experiment affordances")
        hidden = entity_list[0].hidden_properties
        for field in self.REQUIRED_HIDDEN_FIELDS:
            value = hidden.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"hidden simulator field {field} must be a finite number")
        if not -0.25 <= float(hidden["raw_effect"]) <= 0.25:
            raise ValueError("raw_effect must be within [-0.25, 0.25]")
        if not -0.25 <= float(hidden["processed_effect"]) <= 0.25:
            raise ValueError("processed_effect must be within [-0.25, 0.25]")
        if not 0.01 <= float(hidden["processing_cost"]) <= 0.15:
            raise ValueError("processing_cost must be within [0.01, 0.15]")
        self._raw_sampled = False
        self._processed = False
        self._processed_sampled = False
        super().__init__(
            world_id=world_id,
            entities=entity_list,
            agent_location=agent_location,
            grid_size=grid_size,
            initial_energy=initial_energy,
        )

    def _available_affordances(self, entity_id: str) -> tuple[str, ...]:
        affordances = ["inspect"]
        if not self._processed:
            if not self._raw_sampled:
                affordances.append("sample_raw")
            affordances.append("process")
        elif not self._processed_sampled:
            affordances.append("sample_processed")
        return tuple(affordances)

    def _handle_interaction(self, action: GenericAction) -> dict[str, Any]:
        target = action.target_entity_id
        entity = self._entities[target]
        hidden = entity.hidden_properties
        interaction = action.parameters["interaction"]
        energy_before = self.energy

        if interaction == "sample_raw":
            if self._raw_sampled or self._processed:
                raise ValueError("raw sample is no longer available")
            self._raw_sampled = True
            expected_delta = float(hidden["raw_effect"])
        elif interaction == "process":
            if self._processed:
                raise ValueError("resource has already been processed")
            self._processed = True
            expected_delta = -float(hidden["processing_cost"])
        elif interaction == "sample_processed":
            if not self._processed or self._processed_sampled:
                raise ValueError("processed sample is not available")
            self._processed_sampled = True
            expected_delta = float(hidden["processed_effect"])
        else:
            raise ValueError("unknown Stage B interaction")

        self.energy = min(1.0, max(0.0, self.energy + expected_delta))
        measured_delta = self.energy - energy_before
        return {
            "action": "interact",
            "succeeded": True,
            "target_entity_id": target,
            "interaction": interaction,
            "parameters": {
                key: value for key, value in action.parameters.items()
                if key != "interaction"
            },
            "energy_delta": measured_delta,
            "energy_after": self.energy,
            "interaction_registered": True,
        }

    def experiment_status(self) -> dict[str, Any]:
        """Public progress counters; deliberately omit all hidden mechanic values."""
        return {
            "raw_sampled": self._raw_sampled,
            "processed": self._processed,
            "processed_sampled": self._processed_sampled,
            "experiments_remaining": (
                int(not self._raw_sampled and not self._processed)
                + int(not self._processed)
                + int(self._processed and not self._processed_sampled)
            ),
        }
