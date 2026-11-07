import unittest
import torch
from reproduction.common import ROOT
from reproduction.textzoom.domain_transfer.train import code_for
from reproduction.textzoom.geometry.model import synthetic_lr

class DomainTransferTests(unittest.TestCase):
    def test_switches_and_private_augmentation(self):
        self.assertEqual(code_for('hr',True,True),'Domain-AHK')
        self.assertNotEqual(code_for('lr',True,True),code_for('hr',True,True))
        x=torch.linspace(-1,1,3*32*128).reshape(1,3,32,128);original=x.clone();state=torch.get_rng_state().clone()
        a=synthetic_lr(x,torch.Generator().manual_seed(42));b=synthetic_lr(x,torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(x,original));self.assertTrue(torch.equal(state,torch.get_rng_state()))
        self.assertTrue(torch.isfinite(a).all());self.assertEqual(a.shape,x.shape)
    def test_baseline_matches_frozen_aligned_entry(self):
        old=ROOT/'reproduction/runs/textzoom-aligned/diagnostics/warmup-supervised/last.pth'
        new=ROOT/'reproduction/runs/textzoom-domain/diagnostics/baseline/last.pth'
        a=torch.load(old,map_location='cpu',weights_only=False)['state_dict'];b=torch.load(new,map_location='cpu',weights_only=False)['state_dict']
        self.assertEqual(a.keys(),b.keys())
        self.assertTrue(all(torch.equal(a[k],b[k]) for k in a),'No-switch entry changed baseline training')
if __name__=='__main__':unittest.main()
