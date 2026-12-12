import unittest

from run_home_acceptance import configuration, development_passed


class QualificationProtocolTest(unittest.TestCase):
    def test_seed_sets_are_disjoint(self):
        sets = [set(range(64000, 64008))]
        for task in (1, 4):
            config = configuration(task)
            sets.extend(set(range(start, start + 120)) for start in config["collection"])
            sets.append(set(range(config["development"], config["development"] + 20)))
            sets.extend(set(range(start, start + 20)) for start in config["holdout"])
        self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))

    def test_development_requires_both_layouts(self):
        def result(moving, fixed, trials=20):
            return {"details": {
                "moving_table": [{"success": int(i < moving)} for i in range(trials)],
                "fixed_table": [{"success": int(i < fixed)} for i in range(trials)],
            }}

        self.assertTrue(development_passed(result(18, 19)))
        self.assertFalse(development_passed(result(20, 17)))
        self.assertFalse(development_passed(result(19, 19, trials=19)))


if __name__ == "__main__":
    unittest.main()
