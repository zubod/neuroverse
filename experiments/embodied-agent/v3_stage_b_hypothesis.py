"""Deterministic Bayesian baseline for Stage B experiment selection.

The learner receives only public observations, generic actions and measured outcomes.
It has no reference to simulator entities, hidden properties or world internals.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

from v3_stage_a_contract import GenericAction, WorldObservation


@dataclass(frozen=True)
class MechanicHypothesis:
    hypothesis_id: str
    raw_effect: float
    processed_effect: float
    processing_cost: float

    def __post_init__(self):
        if not isinstance(self.hypothesis_id, str) or not self.hypothesis_id.strip():
            raise ValueError("hypothesis_id must be non-empty")
        for field in ("raw_effect", "processed_effect", "processing_cost"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{field} must be finite")
        if not -0.25 <= self.raw_effect <= 0.25:
            raise ValueError("raw_effect outside supported hypothesis range")
        if not -0.25 <= self.processed_effect <= 0.25:
            raise ValueError("processed_effect outside supported hypothesis range")
        if not 0.01 <= self.processing_cost <= 0.15:
            raise ValueError("processing_cost outside supported hypothesis range")


DEFAULT_FILTER_HYPOTHESES = (
    MechanicHypothesis("H1", -0.10, 0.20, 0.05),
    MechanicHypothesis("H2", -0.10, -0.20, 0.05),
    MechanicHypothesis("H3", 0.10, 0.20, 0.05),
    MechanicHypothesis("H4", 0.10, -0.20, 0.05),
)


def _entropy_bits(probabilities) -> float:
    return -sum(p * math.log2(p) for p in probabilities if p > 0.0)


def _categorical_entropy(values, weights) -> float:
    groups: dict[Any, float] = {}
    for value, weight in zip(values, weights):
        key = round(float(value), 8)
        groups[key] = groups.get(key, 0.0) + weight
    return _entropy_bits(groups.values())


def _joint_entropy(left, right, weights) -> float:
    groups: dict[tuple[float, float], float] = {}
    for a, b, weight in zip(left, right, weights):
        key = (round(float(a), 8), round(float(b), 8))
        groups[key] = groups.get(key, 0.0) + weight
    return _entropy_bits(groups.values())


class HypothesisBelief:
    """Posterior over explicit candidate rules, updated only from measured outcomes."""

    def __init__(
        self,
        hypotheses=DEFAULT_FILTER_HYPOTHESES,
        *,
        measurement_sigma: float = 0.01,
        novelty_threshold: float = 0.025,
    ) -> None:
        self.hypotheses = tuple(hypotheses)
        if not self.hypotheses:
            raise ValueError("at least one hypothesis is required")
        ids = [item.hypothesis_id for item in self.hypotheses]
        if len(set(ids)) != len(ids):
            raise ValueError("hypothesis IDs must be unique")
        if not math.isfinite(measurement_sigma) or measurement_sigma <= 0.0:
            raise ValueError("measurement_sigma must be positive and finite")
        if not math.isfinite(novelty_threshold) or novelty_threshold <= 0.0:
            raise ValueError("novelty_threshold must be positive and finite")
        self.measurement_sigma = float(measurement_sigma)
        self.novelty_threshold = float(novelty_threshold)
        self.novelty_detected = False
        self.last_prediction_error: float | None = None
        self.novelty_interaction: str | None = None
        self._weights = {item.hypothesis_id: 1.0 / len(self.hypotheses) for item in self.hypotheses}

    @property
    def probabilities(self) -> dict[str, float]:
        return dict(self._weights)

    @property
    def entropy(self) -> float:
        return _entropy_bits(self._weights.values())

    @property
    def most_likely(self) -> str:
        return max(self._weights, key=self._weights.get)

    @property
    def confidence(self) -> float:
        return self._weights[self.most_likely]

    def _prediction(self, hypothesis: MechanicHypothesis, interaction: str) -> float:
        if interaction == "sample_raw":
            return float(hypothesis.raw_effect)
        if interaction == "process":
            return -float(hypothesis.processing_cost)
        if interaction == "sample_processed":
            return float(hypothesis.processed_effect)
        raise ValueError(f"unsupported evidence interaction: {interaction}")

    def expected_outcome(self, interaction: str) -> float:
        """Posterior mean prediction for a candidate experiment."""
        return sum(
            self._weights[item.hypothesis_id] * self._prediction(item, interaction)
            for item in self.hypotheses
        )

    def update(self, action: GenericAction, measured_outcome: Mapping[str, Any]) -> None:
        if self.novelty_detected:
            return
        if not isinstance(action, GenericAction):
            raise TypeError("action must be GenericAction")
        if not isinstance(measured_outcome, Mapping):
            raise TypeError("measured_outcome must be a mapping")
        interaction = action.parameters.get("interaction")
        if interaction not in {"sample_raw", "process", "sample_processed"}:
            raise ValueError("action does not contain a supported experiment interaction")
        observed = measured_outcome.get("energy_delta")
        if isinstance(observed, bool) or not isinstance(observed, (int, float)) or not math.isfinite(observed):
            raise ValueError("measured_outcome.energy_delta must be finite")
        predictions = [
            self._prediction(hypothesis, interaction)
            for hypothesis in self.hypotheses
        ]
        prediction_error = min(abs(float(observed) - prediction) for prediction in predictions)
        self.last_prediction_error = prediction_error
        if prediction_error > self.novelty_threshold:
            # Do not force an unfamiliar outcome into the nearest known hypothesis.
            self.novelty_detected = True
            self.novelty_interaction = interaction
            return
        sigma = self.measurement_sigma
        log_weights = []
        for hypothesis, prediction in zip(self.hypotheses, predictions):
            prior = self._weights[hypothesis.hypothesis_id]
            log_likelihood = -0.5 * ((float(observed) - prediction) / sigma) ** 2
            log_weights.append((hypothesis.hypothesis_id, math.log(max(prior, 1e-300)) + log_likelihood))
        max_log = max(value for _, value in log_weights)
        unnormalized = {
            hypothesis_id: math.exp(value - max_log)
            for hypothesis_id, value in log_weights
        }
        total = sum(unnormalized.values())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("posterior normalization failed")
        self._weights = {key: value / total for key, value in unnormalized.items()}

    def expected_information(self, interaction: str) -> float:
        weights = [self._weights[item.hypothesis_id] for item in self.hypotheses]
        if interaction == "sample_raw":
            return _categorical_entropy(
                [item.raw_effect for item in self.hypotheses], weights
            )
        if interaction == "process":
            return _categorical_entropy(
                [item.processing_cost for item in self.hypotheses], weights
            )
        if interaction == "sample_processed":
            return _categorical_entropy(
                [item.processed_effect for item in self.hypotheses], weights
            )
        raise ValueError(f"unsupported experiment interaction: {interaction}")

    def joint_raw_processed_information(self) -> float:
        weights = [self._weights[item.hypothesis_id] for item in self.hypotheses]
        return _joint_entropy(
            [item.raw_effect for item in self.hypotheses],
            [item.processed_effect for item in self.hypotheses],
            weights,
        )

    def expected_downside(self, interaction: str) -> float:
        weights = [self._weights[item.hypothesis_id] for item in self.hypotheses]
        if interaction == "sample_raw":
            values = [item.raw_effect for item in self.hypotheses]
        elif interaction == "process":
            values = [-item.processing_cost for item in self.hypotheses]
        elif interaction == "sample_processed":
            values = [item.processed_effect for item in self.hypotheses]
        else:
            raise ValueError(f"unsupported experiment interaction: {interaction}")
        return sum(weight * max(0.0, -float(value)) for weight, value in zip(weights, values))


class ExperimentPlanner:
    """Choose the legal experiment with highest information value after downside cost."""

    def __init__(self, belief: HypothesisBelief, *, cost_weight: float = 1.0) -> None:
        if not math.isfinite(cost_weight) or cost_weight < 0.0:
            raise ValueError("cost_weight must be non-negative and finite")
        self.belief = belief
        self.cost_weight = float(cost_weight)

    def score(self, interaction: str) -> float:
        if interaction == "sample_raw":
            # Sampling raw preserves the option to process and sample the same object.
            information = self.belief.joint_raw_processed_information()
            downside = (
                self.belief.expected_downside("sample_raw")
                + self.belief.expected_downside("process")
                + self.belief.expected_downside("sample_processed")
            )
        elif interaction == "process":
            # Processing unlocks the processed sample; include its expected information.
            information = (
                self.belief.expected_information("process")
                + self.belief.expected_information("sample_processed")
            )
            downside = self.belief.expected_downside("process")
        elif interaction == "sample_processed":
            information = self.belief.expected_information("sample_processed")
            downside = self.belief.expected_downside("sample_processed")
        else:
            return float("-inf")
        return information - self.cost_weight * downside

    def choose(self, observation: WorldObservation) -> GenericAction | None:
        if not isinstance(observation, WorldObservation):
            raise TypeError("observation must be WorldObservation")
        if self.belief.novelty_detected:
            return None
        candidates = [
            action for action in observation.legal_actions
            if action.action_type == "interact"
            and action.parameters.get("interaction") in {
                "sample_raw", "process", "sample_processed"
            }
        ]
        if not candidates:
            return None
        candidates.sort(
            key=lambda action: (
                -self.score(action.parameters["interaction"]),
                action.parameters["interaction"],
                action.target_entity_id or "",
            )
        )
        best = candidates[0]
        return best if self.score(best.parameters["interaction"]) > 0.0 else None
