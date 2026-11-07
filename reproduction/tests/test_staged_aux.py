import unittest
import torch
from reproduction.textzoom.staged_aux.quality import phase_for,intermediate,auxiliary_input

class StagedAuxTests(unittest.TestCase):
    def test_boundaries_and_unchanged_primary(self):
        g=torch.Generator().manual_seed(7);hr=torch.rand(2,3,32,128,generator=g)*2-1;lr=hr*.5;original=lr.clone()
        for epoch,domain in [(1,'HR'),(10,'HR'),(11,'MR'),(20,'MR'),(21,'LR'),(30,'LR')]:
            out,label=auxiliary_input(hr,lr,epoch,.1875)
            self.assertEqual(label,domain);self.assertEqual(out.shape,lr.shape)
            if domain=='HR':self.assertIs(out,hr)
            if domain=='LR':self.assertIs(out,lr)
        self.assertTrue(torch.equal(lr,original))
        self.assertIs(auxiliary_input(hr,lr,21,.1875,'constant')[0],hr)
        self.assertEqual([phase_for(e) for e in range(1,31)].count(2),10)
        with self.assertRaises(ValueError):phase_for(31)
    def test_mr_deterministic_and_no_new_grad_path(self):
        hr=torch.randn(2,3,48,96,generator=torch.Generator().manual_seed(8)).clamp(-1,1)
        rng=torch.get_rng_state().clone();before=hr.clone();a=intermediate(hr,.1875);b=intermediate(hr,.1875)
        self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(hr,before));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertFalse(torch.equal(a,hr));self.assertFalse(a.requires_grad);self.assertTrue(torch.isfinite(a).all())
        with self.assertRaises(ValueError):intermediate(hr,1.)
if __name__=='__main__':unittest.main()
