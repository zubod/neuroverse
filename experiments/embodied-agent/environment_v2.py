"""Relational-observation v2 of the NEURO CORE survival training twin.

This is an isolated candidate environment. It preserves the transition and reward
rules of EmbodiedSurvivalEnv while removing absolute x/y observations and exposing
action affordances (legal moves, eat-now, drink-now). It does not modify the live
browser simulation or the original v1 environment.
"""
from __future__ import annotations

import numpy as np
from gymnasium import spaces

from environment import EmbodiedSurvivalEnv, MOVE_VECTORS, WORLD_SIZE


class EmbodiedSurvivalEnvV2(EmbodiedSurvivalEnv):
    """Same world dynamics with translation-relational, affordance-aware inputs.

    Observation (25 float32 values, all in [-1, 1]):
      0..2  hunger, thirst, energy
      3     normalized age
      4..8  nearest edible plant dx, dy, distance, biomass, toxicity
      9..11 nearest water-cell dx, dy, distance
      12    local plant density
      13    previous action success
      14    toxicity tolerance
      15    can eat now
      16    can drink now
      17..24 legal movement flags for actions 0..7
    Absolute world coordinates are intentionally omitted.
    """

    OBSERVATION_SIZE = 25

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0,
            shape=(self.OBSERVATION_SIZE,),
            dtype=np.float32,
        )

    def _observation_plant(self):
        viable = [p for p in self.plants if p["biomass"] > 0.08]
        if not viable:
            return None
        edible = [
            p for p in viable
            if p["toxicity"] < self.tolerance + 0.38
        ]
        candidates = edible if edible else viable
        return min(
            candidates,
            key=lambda p: abs(p["x"] - self.x) + abs(p["y"] - self.y),
        )

    def _move_is_legal(self, action):
        dx, dy = MOVE_VECTORS[action]
        nx = int(np.clip(self.x + int(dx), 0, WORLD_SIZE - 1))
        ny = int(np.clip(self.y + int(dy), 0, WORLD_SIZE - 1))
        return (nx, ny) != (self.x, self.y) and (nx, ny) not in self._water_cells()

    def action_masks(self):
        """Return SB3-Contrib validity mask (True means the action is legal now)."""
        observation = self._observation()
        mask = np.ones(10, dtype=np.bool_)
        mask[:8] = observation[17:25] > 0.0
        mask[8] = observation[15] > 0.0
        mask[9] = observation[16] > 0.0
        if not bool(mask.any()):
            raise RuntimeError("environment produced a state with no legal action")
        return mask

    def _observation(self):
        plant = self._observation_plant()
        px, py = (plant["x"], plant["y"]) if plant else (self.x, self.y)
        wx, wy = self._water_target()
        pd = abs(px - self.x) + abs(py - self.y)
        wd = abs(wx - self.x) + abs(wy - self.y)

        local_density = sum(
            1 for p in self.plants
            if p["biomass"] > 0.08
            and abs(p["x"] - self.x) + abs(p["y"] - self.y) <= 5
        ) / 8.0

        can_eat = any(
            p["biomass"] > 0.08
            and abs(p["x"] - self.x) + abs(p["y"] - self.y) <= 1
            and p["toxicity"] < self.tolerance + 0.38
            for p in self.plants
        )
        can_drink = wd <= 1
        unit = lambda value: 2.0 * float(value) - 1.0

        values = [
            unit(self.hunger / 100.0),
            unit(self.thirst / 100.0),
            unit(self.energy / 100.0),
            unit(min(self.age / self.max_steps, 1.0)),
            (px - self.x) / (WORLD_SIZE - 1),
            (py - self.y) / (WORLD_SIZE - 1),
            unit(pd / (2 * (WORLD_SIZE - 1))),
            unit(plant["biomass"] if plant else 0.0),
            unit(plant["toxicity"] if plant else 0.0),
            (wx - self.x) / (WORLD_SIZE - 1),
            (wy - self.y) / (WORLD_SIZE - 1),
            unit(wd / (2 * (WORLD_SIZE - 1))),
            unit(min(local_density, 1.0)),
            unit(self.last_action_success),
            unit(self.tolerance),
            unit(float(can_eat)),
            unit(float(can_drink)),
        ]
        values.extend(unit(float(self._move_is_legal(action))) for action in range(8))

        observation = np.asarray(values, dtype=np.float32)
        if observation.shape != (self.OBSERVATION_SIZE,):
            raise RuntimeError(f"invalid v2 observation shape: {observation.shape}")
        if not np.all(np.isfinite(observation)) or np.any(observation < -1.0) or np.any(observation > 1.0):
            raise RuntimeError("v2 observation contains non-finite or out-of-range values")
        return observation
