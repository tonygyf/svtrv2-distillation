import unittest
from reproduction.textzoom.staged_repeat_analysis import summarize,decision_for

class RepeatAnalysisTests(unittest.TestCase):
    def test_best_and_last_are_not_pooled(self):
        rows=[dict(code='StageAux-S1',kind='last',seed=s,accuracy=a,cer=c) for s,a,c in [(42,68,19),(43,69,20),(44,70,21)]]
        rows.append(dict(code='StageAux-S1',kind='best',seed=42,accuracy=99,cer=1))
        result=summarize(rows)
        self.assertEqual(result['last'][0]['accuracy_mean'],69)
        self.assertEqual(result['last'][0]['accuracy_std'],1)
        self.assertEqual(result['last'][0]['seeds'],[42,43,44])
        self.assertEqual(result['best'][0]['n'],1)
    def test_continuation_requires_three_paired_directions(self):
        def comparison(candidate,control,n=3,mean=.4,directions=3,word=.1):
            return dict(key=candidate+'/'+control,n_seeds=n,statistics=dict(cer_improvement_pp=mean,cer_improved_seeds=directions,word_improvement_pp=word))
        course=comparison('StageAux-S1','Domain-H');kd=comparison('StageAux-S2','StageAux-S1',mean=-.1,directions=1)
        d=decision_for([course,kd]);self.assertTrue(d['course_order_ablation_recommended']);self.assertFalse(d['kd_retention_recommended'])
        course['n_seeds']=2;self.assertFalse(decision_for([course,kd])['course_order_ablation_recommended'])
        course['n_seeds']=3;course['statistics']['cer_improved_seeds']=2;self.assertFalse(decision_for([course,kd])['course_order_ablation_recommended'])
if __name__=='__main__':unittest.main()
