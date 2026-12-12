import unittest

from train_t4_full import FORMAL_SEEDS, FULL_DEVELOPMENT_SEEDS, HOLDOUT_SEEDS, SCREEN_SEEDS, can_qualify


class ScreenTest(unittest.TestCase):
    def test_pilot_protects_confirmatory_batches(self):
        self.assertLessEqual(set(SCREEN_SEEDS), set(FULL_DEVELOPMENT_SEEDS))
        self.assertTrue(set(FULL_DEVELOPMENT_SEEDS).isdisjoint(HOLDOUT_SEEDS))
        self.assertTrue(set(HOLDOUT_SEEDS).isdisjoint(FORMAL_SEEDS))

    def test_two_failures_remain_feasible_but_three_do_not(self):
        pass_layout = [{"success": i < 4} for i in range(6)]
        fail_layout = [{"success": i < 3} for i in range(6)]
        self.assertTrue(can_qualify({"moving_table": pass_layout, "fixed_table": pass_layout}))
        self.assertFalse(can_qualify({"moving_table": pass_layout, "fixed_table": fail_layout}))


if __name__ == "__main__":
    unittest.main()
