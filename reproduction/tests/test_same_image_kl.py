import unittest
import torch
from reproduction.textzoom.drop_path.consistency_loss import symmetric_kl


class SymmetricKLTests(unittest.TestCase):
    def test_identical_is_zero_and_swap_invariant_with_gradients(self):
        torch.manual_seed(2);a=torch.randn(3,5,7,requires_grad=True);b=torch.randn(3,5,7,requires_grad=True)
        torch.testing.assert_close(symmetric_kl(a,a),torch.zeros(3),atol=0,rtol=0)
        torch.testing.assert_close(symmetric_kl(a,b),symmetric_kl(b,a))
        symmetric_kl(a,b).mean().backward()
        self.assertTrue(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all())
        self.assertGreater(float(a.grad.norm()),0);self.assertGreater(float(b.grad.norm()),0)


if __name__=='__main__':unittest.main()
