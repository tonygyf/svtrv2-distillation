import unittest
from reproduction.textzoom.domain_analysis import analyze

def row(code,seed,accuracy,cer):
    return dict(code=code,seed=seed,status='complete',last=dict(accuracy=accuracy,cer=cer))

class DomainAnalysisTests(unittest.TestCase):
    def test_pair_seeds_and_require_replication(self):
        refs=[row('Aligned-E1',42,.67,.20),row('Aligned-E1',43,.65,.22),row('Aligned-E1',44,.66,.21)]
        jobs=[row('Domain-AK',42,.68,.19)]
        r=analyze(dict(jobs=jobs,references=refs))['summaries'][0]
        self.assertAlmostEqual(r['word_gain_pp'],1.);self.assertFalse(r['stable_candidate'])
        jobs += [row('Domain-AK',43,.66,.21),row('Domain-AK',44,.67,.20)]
        r=analyze(dict(jobs=jobs,references=refs))['summaries'][0]
        self.assertTrue(r['stable_candidate']);self.assertEqual(r['cer_better_seeds'],3)
        jobs[-1]['last']['cer']=.22
        r=analyze(dict(jobs=jobs,references=refs))['summaries'][0]
        self.assertFalse(r['stable_candidate'])
if __name__=='__main__':unittest.main()
