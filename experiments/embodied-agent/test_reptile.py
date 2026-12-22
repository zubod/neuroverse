import unittest

import torch

from train_reptile import reptile_outer_update


class ReptileUpdateTests(unittest.TestCase):
    def test_outer_update_moves_toward_mean_task_adaptation(self):
        initial = {"w": torch.tensor([0.0, 2.0])}
        task_a = {"w": torch.tensor([2.0, 4.0])}
        task_b = {"w": torch.tensor([4.0, 0.0])}
        updated = reptile_outer_update(initial, [task_a, task_b], 0.25)
        expected = torch.tensor([0.75, 1.75])
        self.assertTrue(torch.allclose(updated["w"], expected))
        self.assertTrue(torch.equal(initial["w"], torch.tensor([0.0, 2.0])))

    def test_outer_update_rejects_empty_tasks(self):
        with self.assertRaises(ValueError):
            reptile_outer_update({"w": torch.tensor([1.0])}, [], 0.1)

    def test_outer_update_rejects_invalid_step_size(self):
        with self.assertRaises(ValueError):
            reptile_outer_update({"w": torch.tensor([1.0])}, [{"w": torch.tensor([2.0])}], 0.0)

    def test_outer_update_rejects_mismatched_parameters(self):
        with self.assertRaises(ValueError):
            reptile_outer_update(
                {"w": torch.tensor([1.0])},
                [{"other": torch.tensor([2.0])}],
                0.1,
            )


if __name__ == "__main__":
    unittest.main()
