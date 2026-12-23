import unittest

import numpy as np

from diagnose_fixed_state_policy import build_probe_bank


class FixedStateProbeTests(unittest.TestCase):
    def test_probe_bank_is_valid_and_deterministic(self):
        kwargs = {
            "layout_seeds": (17,),
            "distances": (1, 2, 4, 8),
            "positions_per_distance": 1,
            "thirst_values": (65.0,),
            "hunger_values": (35.0,),
            "energy_values": (80.0,),
            "last_action_success_values": (0.0, 1.0),
        }
        observations_a, metadata_a, hash_a = build_probe_bank(**kwargs)
        observations_b, metadata_b, hash_b = build_probe_bank(**kwargs)

        self.assertEqual(observations_a.shape, (4 * 4 * 1 * 1 * 1 * 1 * 2, 17))
        self.assertTrue(np.isfinite(observations_a).all())
        self.assertTrue(np.all(observations_a >= -1.0))
        self.assertTrue(np.all(observations_a <= 1.0))
        self.assertEqual(metadata_a, metadata_b)
        self.assertEqual(hash_a, hash_b)
        self.assertEqual(observations_a.tobytes(), observations_b.tobytes())
        self.assertEqual(
            sorted(set(row["distance"] for row in metadata_a)),
            [1, 2, 4, 8],
        )

    def test_probe_bank_includes_identical_state_factors_for_each_task(self):
        observations, metadata, _ = build_probe_bank(
            tasks=None,
            layout_seeds=(23,),
            distances=(1,),
            positions_per_distance=1,
            thirst_values=(35.0, 65.0),
            hunger_values=(35.0,),
            energy_values=(90.0,),
            last_action_success_values=(0.0,),
        )
        self.assertEqual(len(observations), 4 * 1 * 2)
        for task_index in range(4):
            rows = [row for row in metadata if row["task_index"] == task_index]
            self.assertEqual(sorted(row["thirst"] for row in rows), [35.0, 65.0])


if __name__ == "__main__":
    unittest.main()
