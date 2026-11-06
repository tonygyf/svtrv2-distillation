import unittest
import torch
from reproduction.textzoom.agrd import local_match,transport,sensitivity,ResidualProbe
class Checks(unittest.TestCase):
    def test_identity_and_zero_ties_keep_coordinates(self):
        torch.manual_seed(5)
        for x in [torch.randn(2,32,4,9),torch.zeros(2,32,4,9)]:
            aligned,ids,offsets=local_match(x,x)
            self.assertTrue(torch.equal(x,aligned));self.assertTrue(torch.equal(offsets,torch.zeros_like(offsets)))
    def test_known_horizontal_shift_and_mask_transport(self):
        torch.manual_seed(9);hr=torch.randn(1,48,4,12);lr=torch.roll(hr,1,-1)
        aligned,ids,_=local_match(lr,hr)
        self.assertTrue(torch.equal(aligned[:,:,:,1:],lr[:,:,:,1:]))
        mask=torch.randn_like(hr);self.assertTrue(torch.equal(transport(mask,ids)[:,:,:,1:],torch.roll(mask,1,-1)[:,:,:,1:]))
    def test_sensitivity_detached_bounded_and_scale_invariant(self):
        g=torch.randn(2,16,4,8,requires_grad=True);a=sensitivity(g)
        self.assertFalse(a.requires_grad);self.assertTrue(((a>=0)&(a<=1)).all())
        self.assertTrue(torch.allclose(a,sensitivity(10*g),atol=1e-6));self.assertEqual(float(sensitivity(torch.zeros_like(g)).sum()),0)
    def test_probe_has_no_hr_or_label_input_and_updates(self):
        p=ResidualProbe(8);x=torch.randn(3,8,4,9);opt=torch.optim.Adam(p.parameters(),lr=.01)
        before=p(x);self.assertEqual(float(before.detach().abs().sum()),0.)
        loss=(before-torch.randn_like(before)).square().mean();loss.backward();opt.step()
        self.assertGreater(float(p(x).detach().abs().sum()),0.)
if __name__=='__main__':unittest.main()
