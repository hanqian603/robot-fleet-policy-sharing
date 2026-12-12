import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import verify19 as v


class Test19(unittest.TestCase):
    def test_cohort(self):
        hashes = v.inputs()
        first = v.load(v.results/'A_00.json')
        v.check_record(first,'A',0,hashes,{})
        for k,value in [('method','S'),('steps',301),('task','T3'),('view','V4'),
                        ('seed',190121),('success',2),*[(k,'0'*64) for k in v.hash_fields]]:
            with self.subTest(k=k),self.assertRaises(AssertionError):
                physical = {}
                v.check_record(first,'A',0,hashes,physical)
                fake = copy.deepcopy(first)
                fake['rows'][0][k] = value
                v.check_record(fake,'A',0,hashes,physical)
        for k,value in [('mask',14),('model_ms',-1),('service_ms',0)]:
            with self.subTest(k=k),self.assertRaises(AssertionError):
                fake = copy.deepcopy(first)
                fake['times'][0][k] = value
                v.check_record(fake,'A',0,hashes,{})

    def test_prefix(self):
        for tower,n in [('featurizer',16),('fused_featurizer',18)]:
            base = 'vision_backbone.'+tower+'.'
            self.assertTrue(v.is_prefix(base+'patch_embed.proj.weight'))
            self.assertTrue(v.is_prefix(base+f'blocks.{n-1}.attn.proj.weight'))
            self.assertFalse(v.is_prefix(base+f'blocks.{n}.attn.proj.weight'))
        for k in ['language_model.model.layers.0.weight','action_queries.weight','projector.fc1.weight']:
            self.assertFalse(v.is_prefix(k))

    def test_stats(self):
        rows = [dict(method=m,task=t,seed=s,success=int(m=='M' and t=='T2'))
                for m in v.methods for t in v.tasks for s in v.seeds]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'synthetic.csv'
            with path.open('w',newline='') as f:
                w = csv.DictWriter(f,fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            stats = json.loads(subprocess.check_output([sys.executable,str(v.code/'review19.py'),str(path)]))
        _,_,tests = v.paired(rows,stats)
        self.assertEqual(tests[1]['p'],2**-49)
        self.assertEqual(tests[1]['holm'],28*2**-49)
        self.assertEqual(tests[0]['p'],1.)
        stats['tests'][1]['holm'] = 0
        with self.assertRaises(AssertionError):
            v.paired(rows,stats)


if __name__=='__main__':
    unittest.main()
