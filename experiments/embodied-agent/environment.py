"""Small, isolated survival-learning environment for the NEURO CORE embodied-agent pilot.
This is an experimental training twin, not a modification of the live NEUROVERSE world.
The initial policy is randomly initialized and receives no scripted survival knowledge.
"""
from __future__ import annotations
from typing import Any
import gymnasium as gym
import numpy as np
from gymnasium import spaces

WORLD_SIZE = 32
MAX_STEPS = 3000
MOVE_VECTORS = np.asarray([
    (-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0),
    (-1, 1), (0, 1), (1, 1),
], dtype=np.int8)

class EmbodiedSurvivalEnv(gym.Env):
    """Grid world with hunger, thirst, energy, plants, water and episodic memory."""
    metadata = {"render_modes": []}

    DEFAULT_TASK = {
        "water_center": (16, 16),
        "plant_count": 75,
        "toxicity_max": 0.7,
        "hunger_rate": 0.43,
        "thirst_rate": 0.52,
        "energy_decay": 0.11,
        "plant_regrowth": 0.00095,
    }

    def __init__(self, max_steps: int = MAX_STEPS, task_config=None, task_configs=None):
        super().__init__()
        self.max_steps = int(max_steps)
        self.task_config = dict(self.DEFAULT_TASK)
        if task_config:
            self.task_config.update(task_config)
        self.task_configs = [dict(x) for x in task_configs] if task_configs else None
        self._validate_task(self.task_config)
        if self.task_configs:
            for task in self.task_configs:
                self._validate_task({**self.DEFAULT_TASK, **task})
        self.action_space = spaces.Discrete(10)  # 0..7 move, 8 eat, 9 drink
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(17,), dtype=np.float32)
        self.plants = []
        self.visited = np.zeros((WORLD_SIZE, WORLD_SIZE), dtype=np.bool_)
        self.x = self.y = self.age = self.steps = 0
        self.hunger = self.thirst = self.energy = 0.0
        self.last_action_success = 0.0
        self.tolerance = 0.45
        self.food_eaten = self.water_drunk = self.water_attempts = 0
        self.episode_return = 0.0
        self._reset_diagnostics()

    def _reset_diagnostics(self):
        self.eat_attempts = 0
        self.failed_eat_attempts = 0
        self.failed_drink_attempts = 0
        self.blocked_moves = 0
        self.action_counts = np.zeros(10, dtype=np.int64)
        self.water_distance_sum = 0.0
        self.water_distance_samples = 0
        self.reward_totals = {
            "need_relief": 0.0,
            "survival_bonus": 0.0,
            "exploration": 0.0,
            "invalid_action": 0.0,
            "clipped_reward": 0.0,
            "terminal_penalty": 0.0,
        }

    @staticmethod
    def _clip(value, low, high):
        return float(np.clip(value, low, high))

    @staticmethod
    def _validate_task(task):
        cx, cy = task["water_center"]
        if not (2 <= int(cx) < WORLD_SIZE - 2 and 2 <= int(cy) < WORLD_SIZE - 2):
            raise ValueError("water_center must be at least two cells from world edges")
        if not (10 <= int(task["plant_count"]) <= 200):
            raise ValueError("plant_count must be between 10 and 200")
        for key in ("toxicity_max", "hunger_rate", "thirst_rate", "energy_decay", "plant_regrowth"):
            if float(task[key]) < 0:
                raise ValueError(f"{key} must be non-negative")
        if float(task["toxicity_max"]) > 1:
            raise ValueError("toxicity_max must be <= 1")

    def _water_cells(self):
        cx, cy = self.task_config["water_center"]
        return [(x, y) for x in (cx - 1, cx) for y in (cy - 1, cy, cy + 1)]

    def _water_target(self):
        return min(self._water_cells(), key=lambda p: abs(p[0]-self.x) + abs(p[1]-self.y))

    def _nearest_plant(self):
        candidates = [p for p in self.plants if p["biomass"] > 0.08]
        if not candidates:
            return None
        return min(candidates, key=lambda p: abs(p["x"]-self.x) + abs(p["y"]-self.y))

    def _observation(self):
        plant = self._nearest_plant()
        px, py = (plant["x"], plant["y"]) if plant else (self.x, self.y)
        wx, wy = self._water_target()
        pd = abs(px-self.x) + abs(py-self.y)
        wd = abs(wx-self.x) + abs(wy-self.y)
        local_density = sum(1 for p in self.plants if p["biomass"] > 0.08
            and abs(p["x"]-self.x) + abs(p["y"]-self.y) <= 5) / 8.0
        unit = lambda value: 2.0 * float(value) - 1.0
        values = [
            unit(self.hunger / 100), unit(self.thirst / 100), unit(self.energy / 100),
            unit(self.x / (WORLD_SIZE - 1)), unit(self.y / (WORLD_SIZE - 1)),
            unit(min(self.age / self.max_steps, 1.0)),
            (px-self.x)/(WORLD_SIZE-1), (py-self.y)/(WORLD_SIZE-1),
            unit(pd/(2*(WORLD_SIZE-1))), unit(plant["biomass"] if plant else 0.0),
            (wx-self.x)/(WORLD_SIZE-1), (wy-self.y)/(WORLD_SIZE-1),
            unit(wd/(2*(WORLD_SIZE-1))), unit(min(local_density, 1.0)),
            unit(self.last_action_success),
            unit(plant["toxicity"] if plant else 0.0), unit(self.tolerance),
        ]
        return np.asarray(values, dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "task_config" in options:
            self.task_config = {**self.DEFAULT_TASK, **options["task_config"]}
        elif self.task_configs:
            selected = int(self.np_random.integers(0, len(self.task_configs)))
            self.task_config = {**self.DEFAULT_TASK, **self.task_configs[selected]}
        self._validate_task(self.task_config)
        self.steps = self.age = 0
        self.x = int(self.np_random.integers(0, WORLD_SIZE))
        self.y = int(self.np_random.integers(0, WORLD_SIZE))
        if any((self.x, self.y) == cell for cell in self._water_cells()):
            self.x, self.y = 4, 4
        self.hunger = float(self.np_random.uniform(8, 24))
        self.thirst = float(self.np_random.uniform(8, 24))
        self.energy = float(self.np_random.uniform(82, 100))
        self.last_action_success = 0.0
        self.tolerance = float(self.np_random.uniform(0.25, 0.75))
        self.food_eaten = self.water_drunk = self.water_attempts = 0
        self.episode_return = 0.0
        self._reset_diagnostics()
        self.visited.fill(False)
        self.visited[self.x, self.y] = True
        occupied = set(self._water_cells())
        self.plants = []
        while len(self.plants) < int(self.task_config["plant_count"]):
            px = int(self.np_random.integers(0, WORLD_SIZE))
            py = int(self.np_random.integers(0, WORLD_SIZE))
            if (px, py) in occupied or (px, py) == (self.x, self.y):
                continue
            if any(abs(px-p["x"]) + abs(py-p["y"]) < 2 for p in self.plants):
                continue
            occupied.add((px, py))
            self.plants.append({"x":px, "y":py,
                "biomass":float(self.np_random.uniform(.45, 1.0)),
                "nutrition":float(self.np_random.uniform(.6, 1.2)),
                "toxicity":float(self.np_random.uniform(0.0, self.task_config["toxicity_max"]))})
        return self._observation(), {"food_eaten":0, "water_drunk":0, "survival_steps":0}

    def step(self, action):
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")
        self.action_counts[action] += 1
        old_hunger, old_thirst, old_energy = self.hunger, self.thirst, self.energy
        self.steps += 1
        self.age += 1
        self.hunger = self._clip(self.hunger + self.task_config["hunger_rate"], 0, 100)
        self.thirst = self._clip(self.thirst + self.task_config["thirst_rate"], 0, 100)
        self.energy = self._clip(self.energy - self.task_config["energy_decay"], 0, 100)
        self.last_action_success = 0.0
        new_cell = False

        if action < 8:
            dx, dy = MOVE_VECTORS[action]
            nx = int(np.clip(self.x + int(dx), 0, WORLD_SIZE-1))
            ny = int(np.clip(self.y + int(dy), 0, WORLD_SIZE-1))
            if (nx, ny) not in self._water_cells():
                if (nx, ny) == (self.x, self.y):
                    # Clipping can turn an outward boundary move into a no-op.
                    # Report it as blocked/failed rather than successful movement.
                    self.blocked_moves += 1
                else:
                    new_cell = not self.visited[nx, ny]
                    self.x, self.y = nx, ny
                    self.last_action_success = 1.0
            else:
                self.blocked_moves += 1
        elif action == 8:
            self.eat_attempts += 1
            nearby = [p for p in self.plants if p["biomass"] > .08
                and abs(p["x"]-self.x) + abs(p["y"]-self.y) <= 1
                and p["toxicity"] < self.tolerance + .38]
            if nearby:
                plant = min(nearby, key=lambda p: abs(p["x"]-self.x)+abs(p["y"]-self.y))
                eaten = min(plant["biomass"], .24)
                plant["biomass"] -= eaten
                self.hunger = self._clip(self.hunger - eaten*125, 0, 100)
                self.energy = self._clip(self.energy + eaten*62*plant["nutrition"], 0, 100)
                self.food_eaten += 1
                self.last_action_success = 1.0
            else:
                self.failed_eat_attempts += 1
        else:
            self.water_attempts += 1
            if min(abs(wx-self.x) + abs(wy-self.y) for wx, wy in self._water_cells()) <= 1:
                self.thirst = self._clip(self.thirst - 24, 0, 100)
                self.energy = self._clip(self.energy + 1.4, 0, 100)
                self.water_drunk += 1
                self.last_action_success = 1.0
            else:
                self.failed_drink_attempts += 1

        self.visited[self.x, self.y] = True
        for plant in self.plants:
            plant["biomass"] = min(1.0, plant["biomass"] + self.task_config["plant_regrowth"])
        need_relief = ((old_hunger-self.hunger) + (old_thirst-self.thirst)
                       + .25*(self.energy-old_energy)) / 100.0
        exploration = .015 if new_cell else 0.0
        invalid = -.006 if self.last_action_success == 0.0 else 0.0
        survival_bonus = .002
        unclipped_reward = need_relief + survival_bonus + exploration + invalid
        clipped_reward = float(np.clip(unclipped_reward, -.1, .1))
        terminated = self.hunger >= 100 or self.thirst >= 100 or self.energy <= 0
        truncated = self.steps >= self.max_steps
        terminal_penalty = -1.0 if terminated else 0.0
        reward = clipped_reward + terminal_penalty
        self.reward_totals["need_relief"] += need_relief
        self.reward_totals["survival_bonus"] += survival_bonus
        self.reward_totals["exploration"] += exploration
        self.reward_totals["invalid_action"] += invalid
        self.reward_totals["clipped_reward"] += clipped_reward
        self.reward_totals["terminal_penalty"] += terminal_penalty
        self.episode_return += reward
        water_distance = min(abs(wx-self.x) + abs(wy-self.y) for wx, wy in self._water_cells())
        self.water_distance_sum += water_distance
        self.water_distance_samples += 1
        if terminated:
            termination_reason = (
                "hunger" if self.hunger >= 100 else
                "thirst" if self.thirst >= 100 else "energy"
            )
        elif truncated:
            termination_reason = "max_steps"
        else:
            termination_reason = "ongoing"
        reward_components = dict(self.reward_totals)
        info: dict[str, Any] = {
            "food_eaten": self.food_eaten,
            "water_drunk": self.water_drunk,
            "water_attempts": self.water_attempts,
            "eat_attempts": self.eat_attempts,
            "failed_eat_attempts": self.failed_eat_attempts,
            "failed_drink_attempts": self.failed_drink_attempts,
            "blocked_moves": self.blocked_moves,
            "move_actions": int(self.action_counts[:8].sum()),
            "eat_actions": int(self.action_counts[8]),
            "drink_actions": int(self.action_counts[9]),
            "action_counts": self.action_counts.tolist(),
            "water_distance": water_distance,
            "water_distance_final": water_distance,
            "water_distance_mean": self.water_distance_sum / max(1, self.water_distance_samples),
            "survival_steps": self.steps,
            "episode_return": self.episode_return,
            "hunger": self.hunger,
            "thirst": self.thirst,
            "energy": self.energy,
            "termination_reason": termination_reason,
            "reward_components": reward_components,
        }
        return self._observation(), reward, terminated, truncated, info
