import unittest
from reproduction.textzoom import order_repeat_analysis as report
from reproduction.textzoom import staged_repeat_analysis as common

class OrderRepeatTests(unittest.TestCase):
    def setUp(self):
        self.old={key:getattr(common,key) for key in ['CODES','PAIRS','NAMES','OUT','folder_for']};report.setup()
    def tearDown(self):
        for key,value in self.old.items():setattr(common,key,value)
    def test_last_best_and_single_seed_control_remain_separate(self):
        rows=[dict(code='Order-Mixed',kind='last',seed=s,accuracy=a,cer=c) for s,a,c in [(42,68,19),(43,69,20),(44,70,21)]]
        rows.extend([dict(code='Order-Mixed',kind='best',seed=42,accuracy=99,cer=1),dict(code='Domain-L',kind='last',seed=42,accuracy=67,cer=19)])
        result=common.summarize(rows)
        mixed=next(r for r in result['last'] if r['code']=='Order-Mixed');single=next(r for r in result['last'] if r['code']=='Domain-L')
        self.assertEqual((mixed['accuracy_mean'],mixed['accuracy_std'],mixed['n']),(69,1,3))
        self.assertEqual((single['n'],single['cer_std']),(1,None))
        self.assertEqual(result['best'][0]['accuracy_mean'],99)
    def test_cross_zero_is_not_interpreted_as_equivalence(self):
        comparisons=[dict(key=a+'/'+b,candidate=a,control=b,n_seeds=1 if b=='Domain-L' else 3,per_seed=[dict(edit_type_reduction=dict(replace=3,delete=-2,insert=1))],statistics=dict(cer_improvement_pp=.1,cer_improved_seeds=2,crossed_seed_image_ci95=dict(cer=[-.2,.4]))) for a,b in report.PAIRS]
        result=report.interpretation(comparisons)
        self.assertIn('不能确定优劣或等效',result['fixed_stages'])
        self.assertIn('seed42',result['double_lr'])
        self.assertIn('本轮到此停止',result['next_step'])
        self.assertIn('删除减少-2',result['reverse_errors'])
if __name__=='__main__':unittest.main()
