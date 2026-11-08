import ast,unittest
from pathlib import Path
import torch
from reproduction.textzoom.endpoint_controls.quality import COURSES,auxiliary_input

class EndpointTests(unittest.TestCase):
    def test_phases_exposures_and_primary_unchanged(self):
        hr=torch.rand(2,3,32,128,generator=torch.Generator().manual_seed(1));lr=hr*.4;original=lr.clone()
        for course,domains in COURSES.items():
            counts={k:0 for k in ['HR','MR','LR']}
            for epoch in range(1,31):
                value,c,domain=auxiliary_input(hr,lr,epoch,.1875,course,['a','b'],{},None)
                self.assertEqual(domain,domains[(epoch-1)//10]);self.assertEqual(value.shape,lr.shape)
                for k in counts:counts[k]+=c[k]
            self.assertEqual(counts,{k:20*domains.count(k) for k in counts})
        self.assertTrue(torch.equal(lr,original))
        with self.assertRaises(ValueError):auxiliary_input(hr,lr,31,.1875,'hr-mr-hr',['a','b'],{},None)
    def test_optimization_and_evaluation_body_is_identical(self):
        root=Path(__file__).resolve().parents[2]/'reproduction/textzoom'
        def body(path):
            source=path.read_text();source=source[source.index("    if (out/'config.json').exists():"):]
            return ast.dump(ast.parse('def checked():\n'+source[:source.index("if __name__=='__main__':")]))
        self.assertEqual(body(root/'order_controls/train.py'),body(root/'endpoint_controls/train.py'))
if __name__=='__main__':unittest.main()
