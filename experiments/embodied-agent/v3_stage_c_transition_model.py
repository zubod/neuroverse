"""Compact online one-step transition model for the isolated V3 prototype.

It predicts measured energy consequences and next public affordances before an action,
then updates from the observed transition. This is a statistical baseline, not a
neural world model.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
import math
from typing import Any, Mapping

from v3_stage_a_contract import GenericAction, WorldObservation


@dataclass(frozen=True)
class OneStepPrediction:
    action_token: str
    predicted_energy_delta: float
    energy_uncertainty: float
    predicted_next_energy: float
    predicted_next_affordances: tuple[str, ...] | None
    affordance_confidence: float
    predicted_state_version: int


@dataclass
class _RunningStats:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    @property
    def sample_std(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(max(0.0, self.m2 / (self.count - 1)))


class OnlineTransitionModel:
    """Online empirical predictor with explicit uncertainty and surprise detection."""

    def __init__(
        self,
        *,
        prior_std: float = 0.15,
        uncertainty_floor: float = 0.05,
        novelty_sigma_threshold: float = 3.0,
        novelty_absolute_threshold: float = 0.10,
    ) -> None:
        for name, value in (
            ("prior_std", prior_std),
            ("uncertainty_floor", uncertainty_floor),
            ("novelty_sigma_threshold", novelty_sigma_threshold),
            ("novelty_absolute_threshold", novelty_absolute_threshold),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive and finite")
        self.prior_std = float(prior_std)
        self.uncertainty_floor = float(uncertainty_floor)
        self.novelty_sigma_threshold = float(novelty_sigma_threshold)
        self.novelty_absolute_threshold = float(novelty_absolute_threshold)
        self._outcomes: dict[tuple[str, str], _RunningStats] = defaultdict(_RunningStats)
        self._affordance_transitions: dict[
            tuple[str, str, tuple[str, ...]], dict[tuple[str, ...], int]
        ] = defaultdict(lambda: defaultdict(int))
        self.observation_count = 0
        self.novelty_count = 0

    @staticmethod
    def _action_token(action: GenericAction) -> str:
        if action.action_type == "interact":
            return str(action.parameters["interaction"])
        if action.action_type == "move":
            return f"move:{action.parameters['dx']}:{action.parameters['dy']}"
        return action.action_type

    @staticmethod
    def _target_entity(observation: WorldObservation, action: GenericAction):
        if action.target_entity_id is None:
            return None
        for entity in observation.entities:
            if entity.entity_id == action.target_entity_id:
                return entity
        raise ValueError("action target is not present in the observation")

    @classmethod
    def _visible_signature(cls, observation: WorldObservation, action: GenericAction) -> str:
        entity = cls._target_entity(observation, action)
        if entity is None:
            payload = {"type_token": "agent", "visible_attributes": {}}
        else:
            payload = {
                "type_token": entity.type_token,
                "visible_attributes": dict(entity.visible_attributes),
            }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def _current_affordances(cls, observation: WorldObservation, action: GenericAction):
        entity = cls._target_entity(observation, action)
        return tuple(sorted(entity.affordances)) if entity is not None else ()

    def _validate_action(self, observation: WorldObservation, action: GenericAction) -> None:
        if not isinstance(observation, WorldObservation):
            raise TypeError("observation must be WorldObservation")
        if not isinstance(action, GenericAction):
            raise TypeError("action must be GenericAction")
        if action.expected_state_version != observation.state_version:
            raise ValueError("action state version does not match observation")
        if action not in observation.legal_actions:
            raise ValueError("action is not legal in the supplied observation")

    def predict(self, observation: WorldObservation, action: GenericAction) -> OneStepPrediction:
        self._validate_action(observation, action)
        token = self._action_token(action)
        signature = self._visible_signature(observation, action)
        stats = self._outcomes[(token, signature)]
        if stats.count == 0:
            predicted_delta = 0.0
            uncertainty = self.prior_std
        else:
            predicted_delta = stats.mean
            uncertainty = max(self.uncertainty_floor, stats.sample_std)
        current_energy = float(observation.agent_state.get("energy", 0.5))
        predicted_energy = min(1.0, max(0.0, current_energy + predicted_delta))

        current_affordances = self._current_affordances(observation, action)
        transition_key = (token, signature, current_affordances)
        outcomes = self._affordance_transitions.get(transition_key, {})
        if outcomes:
            predicted_affordances, count = max(
                outcomes.items(), key=lambda item: (item[1], item[0])
            )
            confidence = count / sum(outcomes.values())
        else:
            predicted_affordances = None
            confidence = 0.0

        return OneStepPrediction(
            action_token=token,
            predicted_energy_delta=predicted_delta,
            energy_uncertainty=uncertainty,
            predicted_next_energy=predicted_energy,
            predicted_next_affordances=predicted_affordances,
            affordance_confidence=confidence,
            predicted_state_version=observation.state_version + 1,
        )

    def update(
        self,
        before: WorldObservation,
        action: GenericAction,
        after: WorldObservation,
        measured_outcome: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        prediction = self.predict(before, action)
        if not isinstance(after, WorldObservation):
            raise TypeError("after must be WorldObservation")
        if after.state_version != prediction.predicted_state_version:
            raise ValueError("after observation must be exactly one state version later")
        if not isinstance(measured_outcome, Mapping):
            measured_outcome = {}
        measured_delta = measured_outcome.get("energy_delta")
        if measured_delta is None:
            measured_delta = (
                float(after.agent_state.get("energy", 0.5))
                - float(before.agent_state.get("energy", 0.5))
            )
        if isinstance(measured_delta, bool) or not isinstance(measured_delta, (int, float)):
            raise ValueError("measured energy_delta must be numeric")
        measured_delta = float(measured_delta)
        if not math.isfinite(measured_delta):
            raise ValueError("measured energy_delta must be finite")

        error = measured_delta - prediction.predicted_energy_delta
        normalized_surprise = abs(error) / max(prediction.energy_uncertainty, 1e-9)
        energy_novelty = (
            abs(error) > self.novelty_absolute_threshold
            and normalized_surprise > self.novelty_sigma_threshold
        )

        token = prediction.action_token
        signature = self._visible_signature(before, action)
        self._outcomes[(token, signature)].update(measured_delta)

        before_affordances = self._current_affordances(before, action)
        after_entity = self._target_entity(after, action)
        after_affordances = (
            tuple(sorted(after_entity.affordances)) if after_entity is not None else ()
        )
        self._affordance_transitions[(token, signature, before_affordances)][after_affordances] += 1
        self.observation_count += 1
        if novelty:
            self.novelty_count += 1

        predicted_affordances = prediction.predicted_next_affordances
        affordance_error = (
            None if predicted_affordances is None
            else predicted_affordances != after_affordances
        )
        novelty = energy_novelty or affordance_error is True
        return {
            "action_token": token,
            "predicted_energy_delta": prediction.predicted_energy_delta,
            "measured_energy_delta": measured_delta,
            "prediction_error": error,
            "normalized_surprise": normalized_surprise,
            "novelty_detected": novelty,
            "predicted_next_energy": prediction.predicted_next_energy,
            "measured_next_energy": float(after.agent_state.get("energy", 0.5)),
            "predicted_next_affordances": predicted_affordances,
            "measured_next_affordances": after_affordances,
            "affordance_prediction_error": affordance_error,
        }

    def summary(self) -> dict[str, Any]:
        """Public model diagnostics; never contains simulator-only properties."""
        return {
            "observation_count": self.observation_count,
            "novelty_count": self.novelty_count,
            "action_models": {
                f"{token}|{signature}": {
                    "count": stats.count,
                    "mean": stats.mean,
                    "sample_std": stats.sample_std,
                }
                for (token, signature), stats in self._outcomes.items()
            },
            "affordance_transition_count": sum(
                sum(outcomes.values())
                for outcomes in self._affordance_transitions.values()
            ),
        }
