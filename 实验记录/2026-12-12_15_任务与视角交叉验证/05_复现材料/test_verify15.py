"""Negative and positive checks for the archived cross-view experiment."""
import copy
import unittest
import verify15 as v


class IntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fresh = v.validate_states()
        cls.rows = [r for r in v.read() if r["seed"] == "150120"]

    def check(self, rows):
        return v.verify(rows, self.fresh, [150120])

    def test_group_size(self):
        self.assertEqual(len(self.check(self.rows)),64)
        with self.assertRaises(AssertionError):
            self.check(self.rows[:-1])
        with self.assertRaises(AssertionError):
            self.check(self.rows + [self.rows[0]])

    def test_corrupt_hash_and_route(self):
        for field in ("front_sha","wrist_sha","settled_sha","state_sha","motor_source","visual_source"):
            with self.subTest(field=field):
                bad=copy.deepcopy(self.rows)
                bad[0][field]="f"*64
                with self.assertRaises(AssertionError):
                    self.check(bad)

    def test_sign_flips(self):
        self.assertEqual(v.cluster_p([1]*8),2/256)
        self.assertEqual(v.cluster_p([0]*8),1.0)


if __name__=="__main__":
    unittest.main()
