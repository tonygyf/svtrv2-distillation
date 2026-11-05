import unittest
import numpy as np
from reproduction.textzoom.analyze_reliability import auc,conditional_rank,eligible_mask,strata_labels,classify,errors

class AnalysisChecks(unittest.TestCase):
    def test_auc_handles_ties_and_one_class(self):
        self.assertEqual(auc([.2,.2,.8,.8],[0,1,0,1]),.5)
        self.assertEqual(auc([0,1,2,3],[0,0,1,1]),1.)
        self.assertEqual(auc([3,2,1,0],[0,0,1,1]),0.)
        self.assertTrue(np.isnan(auc([.1,.9],[1,1])))
    def test_conditional_ranks_remove_between_group_effect(self):
        x=np.r_[np.arange(20),np.arange(20)+100.]
        y=np.r_[-np.arange(20),200.-np.arange(20)]
        groups=np.repeat([0,1],20)
        self.assertGreater(np.corrcoef(x,y)[0,1],0)
        self.assertAlmostEqual(conditional_rank(x,y,groups,np.ones(40,dtype=bool)),-1.)
    def test_sparse_and_constant_strata_are_not_fake_evidence(self):
        groups=np.r_[np.zeros(9,dtype=int),np.ones(10,dtype=int)]
        mask=eligible_mask(groups);self.assertEqual(mask.sum(),10)
        self.assertFalse(mask[:9].any());self.assertTrue(mask[9:].all())
        self.assertTrue(np.isnan(conditional_rank(np.arange(19),np.zeros(19),groups,mask)))
    def test_stratum_boundaries_are_fixed(self):
        actual=strata_labels([0,0,0,1,2,5],[4,5,8,4,7,8])
        np.testing.assert_array_equal(actual,[0,1,2,3,7,8])
    def test_decision_requires_seed_consistency_and_interval(self):
        self.assertEqual(classify([.1,.2,.3],[.01,.4]),'支持')
        self.assertEqual(classify([.1,-.01,.3],[.01,.4]),'证据不足')
        self.assertEqual(classify([.1,.2,.3],[-.01,.4]),'证据不足')
        self.assertEqual(classify([-.1,-.2,-.3],[-.4,-.01]),'反向')
        self.assertEqual(classify([None,.1,.2],None),'证据不足')
    def test_edit_operations_use_gt_to_prediction_orientation(self):
        counts,matrix=errors('ab','a');self.assertEqual(counts['delete'],1);self.assertEqual(matrix[('delete','b','∅')],1)
        counts,matrix=errors('ab','abc');self.assertEqual(counts['insert'],1);self.assertEqual(matrix[('insert','∅','c')],1)
        counts,matrix=errors('ab','ax');self.assertEqual(counts['replace'],1);self.assertEqual(matrix[('replace','b','x')],1)

if __name__=='__main__':unittest.main()
