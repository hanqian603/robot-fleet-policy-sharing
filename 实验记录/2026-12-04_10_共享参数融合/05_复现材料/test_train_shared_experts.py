import unittest

import torch

from train_shared_experts import TASK_KEYS, balanced_step


class BalancedStepTest(unittest.TestCase):
    def test_updates_once_using_equal_task_weights(self):
        shared = torch.nn.Parameter(torch.tensor(0.0))
        heads = {key: torch.nn.Parameter(torch.tensor(0.0)) for key in TASK_KEYS}
        params = [shared, *heads.values()]
        optimizer = torch.optim.SGD(params, lr=1.0)
        seen = []
        rates = dict(zip(TASK_KEYS, (0.05, 0.10, 0.15, 0.20)))

        def loss_for(key):
            seen.append(key)
            self.assertEqual(shared.item(), 0.0)
            self.assertEqual(heads[key].item(), 0.0)
            return rates[key] * (shared + heads[key])

        balanced_step(optimizer, params, loss_for)
        self.assertEqual(tuple(seen), TASK_KEYS)
        self.assertAlmostEqual(shared.item(), -0.125)
        for key, head in heads.items():
            self.assertAlmostEqual(head.item(), -rates[key] / 4)


if __name__ == "__main__":
    unittest.main()
