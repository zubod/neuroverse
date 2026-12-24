import unittest

import numpy as np
import torch

from environment_v2 import EmbodiedSurvivalEnvV2
from train_maskable_ppo_v2 import make_maskable_ppo, policy_state_sha256
from train_maskable_reptile_v2 import META_ENVS_DEFAULT
from train_maskable_transfer import make_env
from train_reptile import apply_policy_state, clone_policy_state, reptile_outer_update
from train_transfer import ADAPTATION_BUDGETS


class MaskableReptileTests(unittest.TestCase):
    def test_reptile_outer_update_applies_to_maskable_policy_without_touching_action_legality(self):
        task = {"water_center": (16, 16), "plant_count": 20}
        env = make_env(task_config=task, n_envs=META_ENVS_DEFAULT)
        model = make_maskable_ppo(env, seed=99101, ent_coef=0.005, target_kl=0.03)
        initial = clone_policy_state(model)
        adapted_a = {name: value + 1.0 for name, value in initial.items()}
        adapted_b = {name: value + 3.0 for name, value in initial.items()}
        updated = reptile_outer_update(initial, [adapted_a, adapted_b], 0.1)
        for name, value in initial.items():
            self.assertTrue(torch.allclose(updated[name], value + 0.2))
        before_hash = policy_state_sha256(model)
        apply_policy_state(model, updated)
        self.assertNotEqual(before_hash, policy_state_sha256(model))

        probe_env = EmbodiedSurvivalEnvV2(task_config=task)
        obs, _ = probe_env.reset(seed=99102)
        mask = probe_env.action_masks()
        self.assertTrue(mask.any())
        action, _ = model.predict(obs, action_masks=mask, deterministic=True)
        self.assertTrue(mask[int(np.asarray(action).item())])
        probe_env.close()
        env.close()

    def test_reptile_protocol_uses_four_env_rollout_multiples(self):
        self.assertEqual(META_ENVS_DEFAULT, 4)
        self.assertTrue(all(budget % (256 * META_ENVS_DEFAULT) == 0 for budget in ADAPTATION_BUDGETS))
        self.assertEqual(ADAPTATION_BUDGETS, (0, 1024, 5120, 10240))


if __name__ == "__main__":
    unittest.main()
