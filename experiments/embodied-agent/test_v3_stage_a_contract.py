import unittest

from v3_stage_a_contract import (
    EntityRelation,
    GenericAction,
    ReplayEvent,
    SimulatorEntity,
    WorldObservation,
    build_seeded_fixture,
    canonical_json,
    observation_sha256,
)


def sample_entity():
    return SimulatorEntity(
        entity_id="entity-001",
        true_type="unknown-filter-mechanic",
        observed_type_token="unclassified-object",
        visible_attributes={"appearance": "amber", "surface_hint": "rough"},
        hidden_properties={"effect": "beneficial", "processing_cost": 3},
        location=(4.0, 7.0),
    )


def sample_observation():
    entity = sample_entity().observe()
    return WorldObservation(
        world_id="seeded-world-17",
        state_version=0,
        entities=(entity,),
        agent_state={"energy": 0.8, "thirst": 0.2},
        legal_actions=(
            GenericAction("inspect", 0, target_entity_id="entity-001"),
            GenericAction("interact", 0, target_entity_id="entity-001",
                          parameters={"interaction": "sample"}),
            GenericAction("wait", 0),
        ),
    )


class V3StageAContractTests(unittest.TestCase):
    def test_hidden_simulator_properties_never_enter_observation(self):
        observation = sample_observation()
        payload = canonical_json(observation.to_dict())
        self.assertIn("unclassified-object", payload)
        self.assertIn("amber", payload)
        self.assertNotIn("hidden_properties", payload)
        self.assertNotIn("beneficial", payload)
        self.assertNotIn("processing_cost", payload)
        self.assertNotIn("unknown-filter-mechanic", payload)

    def test_observation_uses_exact_versioned_public_schema(self):
        data = sample_observation().to_dict()
        self.assertEqual(data["schema_version"], "neuro-core.v3.stage-a.observation.v1")
        self.assertEqual(
            set(data),
            {"schema_version", "world_id", "state_version", "entities",
             "agent_state", "legal_actions"},
        )
        self.assertEqual(
            set(data["entities"][0]),
            {"entity_id", "type_token", "visible_attributes", "location",
             "relations", "affordances", "confidence"},
        )

    def test_unknown_type_token_is_supported_without_hardcoded_type_enum(self):
        entity = sample_entity().observe()
        self.assertEqual(entity.type_token, "unclassified-object")
        self.assertEqual(entity.visible_attributes["appearance"], "amber")

    def test_generic_interaction_accepts_new_mechanic_token(self):
        action = GenericAction(
            "interact", 4, target_entity_id="entity-001",
            parameters={"interaction": "filter-sample-v9", "dose": 0.25},
        )
        self.assertEqual(action.to_dict()["parameters"]["interaction"], "filter-sample-v9")

    def test_invalid_move_is_rejected(self):
        with self.assertRaises(ValueError):
            GenericAction("move", 0, parameters={"dx": 0, "dy": 0})
        with self.assertRaises(ValueError):
            GenericAction("move", 0, parameters={"dx": 2, "dy": 0})

    def test_action_preconditions_are_explicit(self):
        with self.assertRaises(ValueError):
            GenericAction("inspect", 0)
        with self.assertRaises(ValueError):
            GenericAction("wait", 0, target_entity_id="entity-001")
        with self.assertRaises(ValueError):
            GenericAction("interact", 0, target_entity_id="entity-001",
                          parameters={"interaction": ""})
        with self.assertRaises(ValueError):
            GenericAction("teleport", 0)

    def test_hidden_visible_attribute_name_collision_is_rejected(self):
        with self.assertRaises(ValueError):
            SimulatorEntity(
                entity_id="e", true_type="t", observed_type_token="unknown",
                visible_attributes={"effect": "unknown"},
                hidden_properties={"effect": "beneficial"},
                location=(0, 0),
            )

    def test_private_fields_are_rejected_from_public_maps(self):
        with self.assertRaises(ValueError):
            SimulatorEntity(
                entity_id="e", true_type="t", observed_type_token="unknown",
                visible_attributes={"_internal": "secret"},
                hidden_properties={}, location=(0, 0),
            )
        with self.assertRaises(ValueError):
            WorldObservation(
                world_id="w", state_version=0, entities=(),
                agent_state={"hidden_state": "secret"}, legal_actions=(),
            )

    def test_relation_targets_must_be_observed(self):
        entity = sample_entity().observe(
            relations=(EntityRelation("near", "missing-entity"),)
        )
        with self.assertRaises(ValueError):
            WorldObservation("w", 0, (entity,), {}, ())

    def test_legal_actions_must_match_observation_version(self):
        with self.assertRaises(ValueError):
            WorldObservation(
                "w", 2, (sample_entity().observe(),), {},
                (GenericAction("wait", 1),),
            )

    def test_seeded_fixture_is_reproducible(self):
        a = build_seeded_fixture(12345)
        b = build_seeded_fixture(12345)
        self.assertEqual(
            [x.observe().to_dict() for x in a],
            [x.observe().to_dict() for x in b],
        )
        self.assertEqual(
            [dict(x.hidden_properties) for x in a],
            [dict(x.hidden_properties) for x in b],
        )
        self.assertNotEqual(
            [x.observe().to_dict() for x in a],
            [x.observe().to_dict() for x in build_seeded_fixture(54321)],
        )

    def test_replay_event_is_versioned_and_contains_only_measured_outcome(self):
        observation = sample_observation()
        event = ReplayEvent(
            sequence=0,
            state_version_before=0,
            state_version_after=1,
            action=GenericAction("interact", 0, target_entity_id="entity-001",
                                 parameters={"interaction": "sample"}),
            measured_outcome={"interaction_succeeded": True, "energy_delta": 0.1},
            observation_sha256=observation_sha256(observation),
        )
        payload = canonical_json(event.to_dict())
        self.assertIn("interaction_succeeded", payload)
        self.assertNotIn("hidden_properties", payload)
        self.assertNotIn("beneficial", payload)
        with self.assertRaises(ValueError):
            ReplayEvent(
                sequence=0, state_version_before=0, state_version_after=1,
                action=GenericAction("wait", 0),
                measured_outcome={"hidden_effect": "beneficial"},
                observation_sha256=observation_sha256(observation),
            )
        with self.assertRaises(ValueError):
            ReplayEvent(
                sequence=0, state_version_before=0, state_version_after=1,
                action=GenericAction("wait", 0),
                measured_outcome={"details": {"hidden_effect": "beneficial"}},
                observation_sha256=observation_sha256(observation),
            )


if __name__ == "__main__":
    unittest.main()
