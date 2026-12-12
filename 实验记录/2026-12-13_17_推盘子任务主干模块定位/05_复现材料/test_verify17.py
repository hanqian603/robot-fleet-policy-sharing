"""Regression tests for the matched design and exact statistics."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import verify17 as v


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hashes = v.inputs()
        cls.rows = []
        for bit in v.configs:
            for s in v.seeds:
                # Synthetic ground truth where V AND L are both required.
                ok = int(bit[0] == bit[2] == '1')
                cls.rows.append(dict(bits=bit,seed=s,task='T2',view='V2',method=v.method(bit),
                                     success=ok,steps=120 if ok else 300,
                                     **{key:cls.hashes[s] for key in v.fields}))

    def test_pairing(self):
        v.validate(self.rows,self.hashes)
        for key,value in [('steps',301),('seed',170138),('success',2),('method','C'),('view','V1'),
                          ('bits','10'),('task','T1'), *[(f,'0'*64) for f in v.fields]]:
            with self.subTest(key=key), self.assertRaises(AssertionError):
                v.validate(self.rows[:-1]+[{**self.rows[-1],key:value}],self.hashes)
        with self.assertRaises(AssertionError):
            v.validate(self.rows[:-1],self.hashes)

    def test_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.csv'
            with path.open('w',newline='') as f:
                writer = csv.DictWriter(f,fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
            review = json.loads(subprocess.check_output([sys.executable,str(v.code/'review17.py'),str(path)]))
        pairs,terms = v.crosscheck(self.rows,review)
        effects = {r['term']:r['pp'] for r in terms}
        self.assertEqual((effects['V'],effects['L'],effects['V×L'],effects['P×Q']),(50,50,100,0))
        self.assertEqual([x['holm'] for x in pairs],[1,8/2**19,1,1,1,8/2**19,1,1])
        review['main_comparisons'][0]['p_holm'] = 0
        with self.assertRaises(AssertionError):
            v.crosscheck(self.rows,review)


if __name__ == '__main__':
    unittest.main()
