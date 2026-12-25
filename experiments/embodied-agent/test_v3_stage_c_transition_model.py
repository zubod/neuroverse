import json
import unittest

from v3_stage_a_contract import GenericAction, ObservedEntity, SimulatorEntity, WorldObservation
from v3_stage_b_filter_world import V3StageBFilterWorld
from v3_stage_c_transition_model import OnlineTransitionModel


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
        world_id="stage-c-transition-test",
        entities=(entity,),
        agent_location=(0, 0),
        grid_size=8,
        initial_energy=0.5,
    )


def take(model, world, interaction):
    before = world.observation()
    action = next(
        item for item in before.legal_actions
        if item.action_type == "interact"
        and item.parameters.get("interaction") == interaction
    )
    prediction = model.predict(before, action)
    result = world.step(action)
    update = model.update(before, action, result.observation, result.outcome)
    return prediction, update


class V3StageCTransitionModelTests(unittest.TestCase):
    def test_unseen_action_starts_with_explicit_uncertainty(self):
        world = make_world()
        observation = world.observation()
        action = next(
            item for item in observation.legal_actions
            if item.parameters.get("interaction") == "sample_raw"
        )
        model = OnlineTransitionModel()
        prediction = model.predict(observation, action)
        self.assertAlmostEqual(prediction.predicted_energy_delta, 0.0)
        self.assertAlmostEqual(prediction.energy_uncertainty, 0.15)
        self.assertAlmostEqual(prediction.predicted_next_energy, 0.5)
        self.assertIsNone(prediction.predicted_next_affordances)
        self.assertEqual(prediction.predicted_state_version, 1)

    def test_online_updates_improve_prediction_for_repeated_visible_context(self):
        model = OnlineTransitionModel()
        first_world = make_world()
        first_prediction, first_update = take(model, first_world, "sample_raw")
        self.assertAlmostEqual(first_prediction.predicted_energy_delta, 0.0)
        self.assertAlmostEqual(first_update["measured_energy_delta"], -0.10)
        second_world = make_world()
        second_prediction, second_update = take(model, second_world, "sample_raw")
        self.assertAlmostEqual(second_prediction.predicted_energy_delta, -0.10)
        self.assertLess(second_prediction.energy_uncertainty, 0.15)
        self.assertAlmostEqual(second_update["prediction_error"], 0.0, places=6)
        self.assertEqual(model.summary()["observation_count"], 2)

    def test_model_predicts_next_public_affordances(self):
        model = OnlineTransitionModel()
        take(model, make_world(), "sample_raw")
        next_world = make_world()
        observation = next_world.observation()
        action = next(
            item for item in observation.legal_actions
            if item.parameters.get("interaction") == "sample_raw"
        )
        prediction = model.predict(observation, action)
        self.assertEqual(prediction.predicted_next_affordances, ("inspect", "process"))
        self.assertAlmostEqual(prediction.affordance_confidence, 1.0)

    def test_unseen_hidden_variant_produces_large_prediction_surprise(self):
        model = OnlineTransitionModel()
        take(model, make_world(-0.10, 0.20, 0.05), "sample_raw")
        take(model, make_world(-0.10, -0.20, 0.05), "sample_raw")
        _, shifted = take(model, make_world(0.10, 0.20, 0.05), "sample_raw")
        self.assertTrue(shifted["novelty_detected"])
        self.assertGreater(shifted["normalized_surprise"], 3.0)
        self.assertEqual(model.novelty_count, 1)

    def test_unexpected_public_affordance_transition_is_also_novel(self):
        model = OnlineTransitionModel()
        take(model, make_world(), "sample_raw")

        world = make_world()
        before = world.observation()
        action = next(
            item for item in before.legal_actions
            if item.parameters.get("interaction") == "sample_raw"
        )
        result = world.step(action)
        original = result.observation.entities[0]
        changed = ObservedEntity(
            entity_id=original.entity_id,
            type_token=original.type_token,
            visible_attributes=original.visible_attributes,
            location=original.location,
            relations=original.relations,
            affordances=tuple(sorted(original.affordances + ("unseen-affordance",))),
            confidence=original.confidence,
        )
        after = WorldObservation(
            world_id=result.observation.world_id,
            state_version=result.observation.state_version,
            entities=(changed,),
            agent_state=result.observation.agent_state,
            legal_actions=(),
        )
        update = model.update(before, action, after, result.outcome)
        self.assertAlmostEqual(update["prediction_error"], 0.0, places=6)
        self.assertTrue(update["affordance_prediction_error"])
        self.assertTrue(update["novelty_detected"])

    def test_model_updates_from_public_state_without_hidden_parameter_access(self):
        model = OnlineTransitionModel()
        world = make_world()
        take(model, world, "sample_raw")
        payload = json.dumps(model.summary(), sort_keys=True)
        for hidden_key in ("raw_effect", "processed_effect", "processing_cost",
                           "filterable-resource", "true_type"):
            self.assertNotIn(hidden_key, payload)

    def test_illegal_actions_and_wrong_transition_versions_are_rejected(self):
        model = OnlineTransitionModel()
        world = make_world()
        observation = world.observation()
        illegal = GenericAction(
            "interact", 0, target_entity_id="filter-001",
            parameters={"interaction": "unknown"},
        )
        with self.assertRaisesRegex(ValueError, "not legal"):
            model.predict(observation, illegal)
        action = next(
            item for item in observation.legal_actions
            if item.parameters.get("interaction") == "sample_raw"
        )
        after = world.step(action).observation
        wrong_after = type(after)(
            world_id=after.world_id,
            state_version=after.state_version + 1,
            entities=after.entities,
            agent_state=after.agent_state,
            legal_actions=(),
        )
        with self.assertRaisesRegex(ValueError, "one state version"):
            model.update(observation, action, wrong_after, {"energy_delta": -0.1})

    def test_prediction_error_and_affordance_error_are_reported(self):
        model = OnlineTransitionModel()
        first_world = make_world()
        take(model, first_world, "sample_raw")
        second_world = make_world()
        prediction, update = take(model, second_world, "sample_raw")
        self.assertAlmostEqual(update["prediction_error"], 0.0, places=6)
        self.assertEqual(update["predicted_next_affordances"], ("inspect", "process"))
        self.assertEqual(update["measured_next_affordances"], ("inspect", "process"))
        self.assertFalse(update["affordance_prediction_error"])


if __name__ == "__main__":
    unittest.main()
