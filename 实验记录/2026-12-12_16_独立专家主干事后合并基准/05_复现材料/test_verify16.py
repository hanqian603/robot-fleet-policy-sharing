"""Regression tests on a copy of the archive. Original data stay read-only."""
import json,shutil,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import verify16 as v

class TestArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hashes=v.inputs()

    def reject(self,change):
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/"results"
            shutil.copytree(v.results,dest)
            p=dest/"C_T2_00.json"
            rows=v.read(p)
            change(rows)
            p.write_text(json.dumps(rows))
            with patch.object(v,"results",dest),self.assertRaises(AssertionError):
                v.episodes(self.hashes)

    def test_intact(self):
        rows,pairs=v.episodes(self.hashes)
        self.assertEqual((len(rows),len(pairs)),(640,80))

    def test_missing_episode(self):
        self.reject(lambda rs:rs.pop())

    def test_wrong_image(self):
        self.reject(lambda rs:rs[0].update(front_sha=rs[1]["front_sha"]))

    def test_seed_reuse(self):
        self.reject(lambda rs:rs[1].update(seed=rs[0]["seed"]))

    def test_unfinished(self):
        self.reject(lambda rs:rs[0].update(steps=140,success=0))

    def test_wrong_task(self):
        self.reject(lambda rs:rs[0].update(task="T4"))

if __name__=="__main__":
    unittest.main()
