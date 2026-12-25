import unittest

from v3_stage_a_contract import GenericAction, SimulatorEntity
from v3_stage_b_filter_world import V3StageBFilterWorld
from v3_stage_b_hypothesis import (
    DEFAULT_FILTER_HYPOTHESES,
    ExperimentPlanner,
    HypothesisBelief,
)


def make_world(raw_effect=-0.10, processed_effect=0.20, processing_cost=0.05):
    entity = SimulatorEntity(
        entity_id="filter-001",
        true_type="filterable-resource",
        observed_type_token="unclassified-object",
        visible_attributes={"appearance": "amber", "surface_hint": "rough"},
        hidden_properties={
            "raw_effect": raw_effect,
            "processed_effect": processed_effect,
            "processing_cost": processing_cost,
        },
        location=(1.0, 0.0),
        affordances=("inspect", "sample_raw", "process", "sample_processed"),
    )
    return V3StageBFilterWorld(
        world_id="matched-filter-control",
        entities=(entity,),
        agent_location=(0, 0),
        grid_size=8,
        initial_energy=0.5,
    )


def choose_action(planner, world):
    action = planner.choose(world.observation())
    if action is None:
        return None
    result = world.step(action)
    planner.belief.update(action, result.outcome)
    return action.parameters["interaction"]


class V3StageBHypothesisTests(unittest.TestCase):
    def test_planner_selects_raw_first_to_preserve_maximum_information(self):
        world = make_world()
        belief = HypothesisBelief()
        planner = ExperimentPlanner(belief)
        self.assertAlmostEqual(belief.entropy, 2.0, places=6)
        self.assertEqual(choose_action(planner, world), "sample_raw")
        self.assertAlmostEqual(belief.entropy, 1.0, places=5)
        self.assertEqual(belief.most_likely, "H1")
        self.assertAlmostEqual(belief.confidence, 0.5, places=5)

    def test_planner_runs_safe_sequence_and_identifies_hidden_variant(self):
        world = make_world(-0.10, 0.20, 0.05)
        belief = HypothesisBelief()
        planner = ExperimentPlanner(belief)
        sequence = [
            choose_action(planner, world),
            choose_action(planner, world),
            choose_action(planner, world),
        ]
        self.assertEqual(sequence, ["sample_raw", "process", "sample_processed"])
        self.assertEqual(belief.most_likely, "H1")
        self.assertGreater(belief.confidence, 0.999)
        self.assertLess(belief.entropy, 0.001)
        self.assertIsNone(planner.choose(world.observation()))

    def test_matched_hidden_variant_is_identified_from_outcomes_not_visible_label(self):
        world = make_world(0.10, 0.20, 0.05)
        belief = HypothesisBelief()
        planner = ExperimentPlanner(belief)
        initial = world.observation()
        self.assertEqual(
            initial.entities[0].visible_attributes,
            make_world(-0.10, 0.20, 0.05).observation().entities[0].visible_attributes,
        )
        self.assertEqual(choose_action(planner, world), "sample_raw")
        self.assertEqual(belief.most_likely, "H3")
        choose_action(planner, world)
        self.assertEqual(choose_action(planner, world), "sample_processed")
        self.assertEqual(belief.most_likely, "H3")
        self.assertGreater(belief.confidence, 0.999)

    def test_processing_step_unlocks_processed_information_without_changing_belief(self):
        world = make_world()
        belief = HypothesisBelief()
        planner = ExperimentPlanner(belief)
        choose_action(planner, world)
        before = belief.probabilities
        self.assertEqual(choose_action(planner, world), "process")
        self.assertEqual(belief.probabilities, before)
        self.assertEqual(choose_action(planner, world), "sample_processed")
        self.assertNotEqual(belief.probabilities, before)

    def test_planner_uses_only_currently_legal_observation_actions(self):
        world = make_world()
        belief = HypothesisBelief()
        planner = ExperimentPlanner(belief)
        world.step(GenericAction("move", 0, parameters={"dx": 0, "dy": 1}))
        self.assertIsNone(planner.choose(world.observation()))

    def test_belief_rejects_non_experiment_actions_and_invalid_measurements(self):
        belief = HypothesisBelief()
        with self.assertRaisesRegex(ValueError, "supported experiment"):
            belief.update(GenericAction("wait", 0), {"energy_delta": 0.0})
        with self.assertRaisesRegex(ValueError, "energy_delta"):
            belief.update(
                GenericAction("interact", 0, target_entity_id="filter-001",
                              parameters={"interaction": "sample_raw"}),
                {},
            )

    def test_default_hypothesis_set_has_matched_raw_groups_and_distinct_joint_rules(self):
        belief = HypothesisBelief(DEFAULT_FILTER_HYPOTHESES)
        self.assertAlmostEqual(belief.expected_information("sample_raw"), 1.0)
        self.assertAlmostEqual(belief.expected_information("process"), 0.0)
        self.assertAlmostEqual(belief.expected_information("sample_processed"), 1.0)
        self.assertAlmostEqual(belief.joint_raw_processed_information(), 2.0)

    def test_unseen_raw_effect_is_flagged_as_novel_and_planner_stops(self):
        world = make_world(-0.05, 0.12, 0.05)
        belief = HypothesisBelief()
        planner = ExperimentPlanner(belief)
        before = belief.probabilities
        action = planner.choose(world.observation())
        self.assertEqual(action.parameters["interaction"], "sample_raw")
        result = world.step(action)
        belief.update(action, result.outcome)
        self.assertTrue(belief.novelty_detected)
        self.assertEqual(belief.novelty_interaction, "sample_raw")
        self.assertGreater(belief.last_prediction_error, belief.novelty_threshold)
        self.assertEqual(belief.probabilities, before)
        self.assertIsNone(planner.choose(world.observation()))

    def test_unseen_processing_cost_is_not_forced_into_known_hypothesis(self):
        belief = HypothesisBelief()
        before = belief.probabilities
        action = GenericAction(
            "interact", 0, target_entity_id="filter-001",
            parameters={"interaction": "process"},
        )
        belief.update(action, {"energy_delta": -0.08})
        self.assertTrue(belief.novelty_detected)
        self.assertEqual(belief.novelty_interaction, "process")
        self.assertEqual(belief.probabilities, before)

    def test_duplicate_hypothesis_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            HypothesisBelief((DEFAULT_FILTER_HYPOTHESES[0], DEFAULT_FILTER_HYPOTHESES[0]))


if __name__ == "__main__":
    unittest.main()
