import unittest
import numpy as np
import torch
from reproduction.textzoom.explore70.quality import assign_quality,training_difficulty,auxiliary_view

class AdaptiveQualityTests(unittest.TestCase):
    def test_first_epoch_matches_shuffle_and_is_reproducible(self):
        scores=np.full(16522,np.nan)
        np.testing.assert_array_equal(assign_quality(scores,42,1,'rank'),assign_quality(scores,42,1,'shuffle'))
    def test_hard_examples_receive_hr_and_easy_receive_lr(self):
        result=assign_quality(np.arange(9.),42,2,'rank')
        np.testing.assert_array_equal(result,np.array([2,2,2,1,1,1,0,0,0]))
    def test_equal_global_exposure_and_private_rng(self):
        np.random.seed(12);before=np.random.get_state();totals=np.zeros(3,dtype=int)
        for epoch in range(1,31):
            a=assign_quality(np.arange(16522.),42,epoch,'rank');b=assign_quality(np.arange(16522.),42,epoch,'shuffle')
            np.testing.assert_array_equal(np.bincount(a,minlength=3),np.bincount(b,minlength=3));totals+=np.bincount(a,minlength=3)
        np.testing.assert_array_equal(totals,[165220]*3);after=np.random.get_state();np.testing.assert_array_equal(before[1],after[1])
    def test_score_detaches_and_censors_ctc_infeasible_repeat(self):
        logits=torch.randn(2,3,4,requires_grad=True);targets=torch.tensor([[1,2,0],[1,1,1]]);lengths=torch.tensor([2,3])
        score,valid=training_difficulty(logits,targets,lengths)
        self.assertTrue(np.isfinite(score[0]));self.assertTrue(np.isnan(score[1]));self.assertEqual(valid.tolist(),[True,False]);self.assertIsNone(logits.grad)
    def test_auxiliary_mixes_only_assigned_views(self):
        hr=torch.ones(3,3,32,128);lr=-torch.ones_like(hr);out,counts=auxiliary_view(hr,lr,[0,1,2],3/16)
        self.assertTrue(torch.equal(out[0],hr[0]));self.assertTrue(torch.equal(out[2],lr[2]));self.assertTrue(torch.allclose(out[1],hr[1]));self.assertEqual(counts,dict(HR=1,MR=1,LR=1))
if __name__=='__main__':unittest.main()
