import unittest
from reproduction.textzoom.endpoint_analysis import PAIRS,decisions

class EndpointAnalysisTests(unittest.TestCase):
    def test_screening_uses_fixed_last_absolute_difference_without_autolaunch(self):
        rows=[]
        for a,b in PAIRS:
            one=a.startswith('End-');rows.append(dict(key=a+'/'+b,seeds=[42] if one else [42,43,44],per_seed=[dict(word_gain_pp=.1)]*(1 if one else 3),statistics=dict(word_improvement_pp=.1,cer_improvement_pp=-.31 if a=='End-HMH' else .1,cer_improved_seeds=2,crossed_seed_image_ci95=dict(cer=[-.2,.4],word=[-.3,.5]))))
        d=decisions(rows)
        self.assertEqual([r['flag_for_possible_replication'] for r in d['mechanism_screens']],[True,False,False])
        self.assertIn('不自动',d['next_step']);self.assertIn('前20轮',d['limits'])
if __name__=='__main__':unittest.main()
