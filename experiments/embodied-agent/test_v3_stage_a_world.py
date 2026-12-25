import json
import unittest

from v3_stage_a_contract import GenericAction, SimulatorEntity
from v3_stage_a_world import V3StageAWorld


def make_world():
    entity = SimulatorEntity(
        entity_id="object-001",
        true_type="unknown-filter",
        observed_type_token="unclassified-object",
        visible_attributes={"appearance": "amber", "surface_hint": "rough"},
        hidden_properties={"effect": "beneficial", "processing_cost": 3},
        location=(1.0, 0.0),
        affordances=("inspect", "filter-sample"),
    )
    return V3StageAWorld(
        world_id="stage-a-seed-17",
        entities=(entity,),
        agent_location=(0, 0),
        grid_size=8,
    )


class V3StageAWorldTests(unittest.TestCase):
    def test_observation_and_snapshot_never_expose_hidden_simulator_state(self):
        world = make_world()
        payload = json.dumps(world.snapshot(), sort_keys=True)
        self.assertIn("unclassified-object", payload)
        self.assertIn("amber", payload)
        self.assertNotIn("beneficial", payload)
        self.assertNotIn("processing_cost", payload)
        self.assertNotIn("unknown-filter", payload)
        self.assertNotIn("hidden_properties", payload)

    def test_observation_is_object_centric_and_actions_are_versioned(self):
        observation = make_world().observation()
        self.assertEqual(observation.state_version, 0)
        self.assertEqual(len(observation.entities), 1)
        self.assertEqual(observation.entities[0].entity_id, "object-001")
        self.assertTrue(all(
            action.expected_state_version == observation.state_version
            for action in observation.legal_actions
        ))

    def test_move_updates_location_and_rejects_stale_action(self):
        world = make_world()
        result = world.step(GenericAction("move", 0, parameters={"dx": 1, "dy": 0}))
        self.assertEqual(result.observation.agent_state["x"], 1)
        self.assertEqual(result.observation.state_version, 1)
        with self.assertRaisesRegex(ValueError, "stale action"):
            world.step(GenericAction("wait", 0))

    def test_inspection_returns_only_visible_attributes(self):
        world = make_world()
        result = world.step(GenericAction("inspect", 0, target_entity_id="object-001"))
        self.assertEqual(result.outcome["visible_attributes"]["appearance"], "amber")
        serialized = json.dumps(result.outcome, sort_keys=True)
        self.assertNotIn("beneficial", serialized)
        self.assertNotIn("processing_cost", serialized)

    def test_generic_interaction_uses_declared_affordance_not_object_specific_action(self):
        world = make_world()
        action = GenericAction(
            "interact", 0, target_entity_id="object-001",
            parameters={"interaction": "filter-sample", "dose": 0.25},
        )
        result = world.step(action)
        self.assertEqual(result.outcome["interaction"], "filter-sample")
        self.assertEqual(result.outcome["parameters"], {"dose": 0.25})
        self.assertTrue(result.outcome["interaction_registered"])
        self.assertEqual(result.observation.agent_state["interaction_count"], 1)

    def test_illegal_target_or_undeclared_interaction_is_rejected(self):
        world = make_world()
        with self.assertRaisesRegex(ValueError, "not legal"):
            world.step(GenericAction("inspect", 0, target_entity_id="missing"))
        with self.assertRaisesRegex(ValueError, "not legal"):
            world.step(GenericAction(
                "interact", 0, target_entity_id="object-001",
                parameters={"interaction": "invented-affordance"},
            ))

    def test_replay_log_is_public_versioned_and_hashes_pre_action_observation(self):
        world = make_world()
        result = world.step(GenericAction("wait", 0))
        event = result.replay_event.to_dict()
        self.assertEqual(event["sequence"], 0)
        self.assertEqual(event["state_version_before"], 0)
        self.assertEqual(event["state_version_after"], 1)
        self.assertEqual(len(event["observation_sha256"]), 64)
        serialized = json.dumps(world.replay_log(), sort_keys=True)
        self.assertNotIn("beneficial", serialized)
        self.assertNotIn("processing_cost", serialized)
        self.assertNotIn("hidden_properties", serialized)

    def test_identical_seed_fixture_and_action_sequence_produce_identical_replay(self):
        def run():
            world = make_world()
            world.step(GenericAction("inspect", 0, target_entity_id="object-001"))
            world.step(GenericAction(
                "interact", 1, target_entity_id="object-001",
                parameters={"interaction": "filter-sample"},
            ))
            world.step(GenericAction("wait", 2))
            return world.snapshot()
        first = make_world()
        first.step(GenericAction("inspect", 0, target_entity_id="object-001"))
        first.step(GenericAction(
            "interact", 1, target_entity_id="object-001",
            parameters={"interaction": "filter-sample"},
        ))
        first.step(GenericAction("wait", 2))
        self.assertTrue(first.verify_replay())
        self.assertEqual(first.snapshot(), first.replay().snapshot())
        self.assertEqual(run(), run())

    def test_seeded_world_factory_is_reproducible(self):
        first = V3StageAWorld.from_seed(12345, entity_count=5)
        second = V3StageAWorld.from_seed(12345, entity_count=5)
        different = V3StageAWorld.from_seed(54321, entity_count=5)
        self.assertEqual(first.observation().to_dict(), second.observation().to_dict())
        self.assertEqual(
            [entity.hidden_properties for entity in first._initial_entities],
            [entity.hidden_properties for entity in second._initial_entities],
        )
        self.assertNotEqual(
            first.observation().to_dict(),
            different.observation().to_dict(),
        )

    def test_world_rejects_out_of_bounds_entities(self):
        entity = SimulatorEntity(
            entity_id="outside", true_type="t", observed_type_token="unknown",
            visible_attributes={}, hidden_properties={}, location=(99.0, 99.0),
        )
        with self.assertRaises(ValueError):
            V3StageAWorld(world_id="bad", entities=(entity,), grid_size=8)


if __name__ == "__main__":
    unittest.main()
