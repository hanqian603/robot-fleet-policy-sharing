import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import verify18 as v
from evaluate18 import shared


class TestDepth(unittest.TestCase):
    def test_boundaries(self):
        for level in range(4):
            for tower,n in [('featurizer',8),('fused_featurizer',9)]:
                prefix = 'vision_backbone.'+tower+'.'
                self.assertEqual(shared(prefix+'patch_embed.proj.weight',level,0),level>0)
                blocks = [i for i in range(n*3) if shared(prefix+f'blocks.{i}.weight',level,0)]
                self.assertEqual(blocks,list(range(n*level)))
            layers = [i for i in range(24) if shared(f'language_model.model.layers.{i}.weight',0,level)]
            self.assertEqual(layers,list(range(8*level)))
            for k in ['projector.fc1.weight','action_queries.weight']:
                self.assertTrue(shared(k,level,level))

    def test_pairing(self):
        h = v.inputs()
        rows = [dict(method=m,task=t,view='V'+t[1],seed=s,success=int(m=='A'),steps=300,
                     state_sha=h[s],settled_sha=h[s],wrist_sha=h[s],
                     front_sha=v.digest((t+str(s)).encode()))
                for m in v.methods for t in v.tasks for s in v.seeds]
        v.validate(rows,h)
        for k,x in [('seed',180120),('view','V1'),('method','X'),('success',2),('steps',301),
                    *[(k,'0'*64) for k in v.fields]]:
            with self.subTest(k=k),self.assertRaises(AssertionError):
                v.validate(rows[:-1]+[{**rows[-1],k:x}],h)
        with self.assertRaises(AssertionError):
            v.validate(rows[:-1],h)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'rows.csv'
            with p.open('w',newline='') as f:
                w = csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            data = json.loads(subprocess.check_output([sys.executable,str(v.code/'review18.py'),str(p)]))
        _,report = v.summary(rows,{},data)
        self.assertEqual(report[1]['p'],2/256)
        self.assertEqual(report[1]['losses'],32)
        self.assertEqual(report[0]['p'],1)


if __name__=='__main__':
    unittest.main()
