import json
import unittest

from v3_stage_a_contract import GenericAction, SimulatorEntity
from v3_stage_b_filter_world import V3StageBFilterWorld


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


def action(world, token, version, **parameters):
    return GenericAction(
        "interact",
        version,
        target_entity_id="filter-001",
        parameters={"interaction": token, **parameters},
    )


def available(world):
    return {
        item.parameters.get("interaction")
        for item in world.observation().legal_actions
        if item.action_type == "interact"
    }


class V3StageBFilterWorldTests(unittest.TestCase):
    def test_matched_controls_have_identical_initial_observations(self):
        beneficial = make_world(-0.10, 0.20, 0.05)
        harmful = make_world(0.10, -0.20, 0.08)
        self.assertEqual(
            beneficial.observation().to_dict(),
            harmful.observation().to_dict(),
        )
        self.assertEqual(
            beneficial.observation().entities[0].visible_attributes,
            harmful.observation().entities[0].visible_attributes,
        )

    def test_raw_sample_exposes_only_measured_consequence(self):
        world = make_world()
        result = world.step(action(world, "sample_raw", 0))
        self.assertAlmostEqual(result.outcome["energy_delta"], -0.10)
        self.assertNotIn("raw_effect", result.outcome)
        self.assertNotIn("processed_effect", result.outcome)
        self.assertNotIn("processing_cost", result.outcome)
        self.assertNotIn("filterable-resource", json.dumps(result.outcome))

    def test_processing_cost_and_processed_effect_are_measured_not_labeled(self):
        world = make_world()
        process = world.step(action(world, "process", 0))
        self.assertAlmostEqual(process.outcome["energy_delta"], -0.05)
        self.assertTrue(process.observation.agent_state["energy"] < 0.5)
        processed = world.step(action(world, "sample_processed", 1))
        self.assertAlmostEqual(processed.outcome["energy_delta"], 0.20)
        payload = json.dumps(world.snapshot(), sort_keys=True)
        for hidden_key in ("raw_effect", "processed_effect", "processing_cost",
                           "filterable-resource"):
            self.assertNotIn(hidden_key, payload)

    def test_dynamic_affordances_enforce_bounded_experiment_sequence(self):
        world = make_world()
        self.assertEqual(available(world), {"sample_raw", "process"})
        world.step(action(world, "sample_raw", 0))
        self.assertEqual(available(world), {"process"})
        with self.assertRaisesRegex(ValueError, "not legal"):
            world.step(action(world, "sample_raw", 1))
        world.step(action(world, "process", 1))
        self.assertEqual(available(world), {"sample_processed"})
        world.step(action(world, "sample_processed", 2))
        self.assertEqual(available(world), set())
        self.assertEqual(world.experiment_status()["experiments_remaining"], 0)
        with self.assertRaisesRegex(ValueError, "not legal"):
            world.step(action(world, "sample_processed", 3))

    def test_same_visible_object_can_produce_different_measured_outcomes(self):
        control_a = make_world(-0.10, 0.20, 0.05)
        control_b = make_world(0.10, -0.20, 0.08)
        result_a = control_a.step(action(control_a, "sample_raw", 0))
        result_b = control_b.step(action(control_b, "sample_raw", 0))
        self.assertEqual(
            result_a.observation.entities[0].visible_attributes,
            result_b.observation.entities[0].visible_attributes,
        )
        self.assertAlmostEqual(result_a.outcome["energy_delta"], -0.10)
        self.assertAlmostEqual(result_b.outcome["energy_delta"], 0.10)

    def test_hidden_state_never_enters_observation_snapshot_or_replay(self):
        world = make_world()
        world.step(action(world, "sample_raw", 0))
        world.step(action(world, "process", 1))
        world.step(action(world, "sample_processed", 2))
        payload = json.dumps({
            "observation": world.observation().to_dict(),
            "snapshot": world.snapshot(),
            "replay": world.replay_log(),
            "status": world.experiment_status(),
        }, sort_keys=True)
        for hidden_key in ("raw_effect", "processed_effect", "processing_cost",
                           "filterable-resource"):
            self.assertNotIn(hidden_key, payload)

    def test_stage_b_replay_reproduces_measured_outcomes_and_state(self):
        world = make_world()
        world.step(action(world, "sample_raw", 0))
        world.step(action(world, "process", 1))
        world.step(action(world, "sample_processed", 2))
        self.assertTrue(world.verify_replay())
        self.assertEqual(world.snapshot(), world.replay().snapshot())

    def test_required_experiment_affordances_are_explicit(self):
        entity = SimulatorEntity(
            entity_id="filter-001",
            true_type="filterable-resource",
            observed_type_token="unclassified-object",
            visible_attributes={"appearance": "amber"},
            hidden_properties={
                "raw_effect": 0.1,
                "processed_effect": 0.2,
                "processing_cost": 0.05,
            },
            location=(1.0, 0.0),
            affordances=("inspect", "sample_raw"),
        )
        with self.assertRaisesRegex(ValueError, "affordances"):
            V3StageBFilterWorld(
                world_id="bad-filter",
                entities=(entity,),
                agent_location=(0, 0),
                grid_size=8,
            )

    def test_hidden_parameter_bounds_are_enforced(self):
        with self.assertRaisesRegex(ValueError, "raw_effect"):
            make_world(0.9, 0.1, 0.05)
        with self.assertRaisesRegex(ValueError, "processing_cost"):
            make_world(0.1, 0.1, 0.0)


if __name__ == "__main__":
    unittest.main()
