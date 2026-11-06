import unittest
import torch
from reproduction.textzoom.geometry.model import LRRestorer,aligned_target,reconstruction_loss
from reproduction.textzoom.geometry.data import GeometryBatchSampler,shape_for

class GeometryTests(unittest.TestCase):
    def test_restorer_starts_as_exact_identity_and_receives_gradients(self):
        x=torch.rand(2,3,16,32)*2-1;m=LRRestorer();y=m(x)
        self.assertTrue(torch.equal(x,y));(y.square().mean()).backward();self.assertGreater(float(m.head.weight.grad.abs().sum()),0)
    def test_alignment_is_training_only_and_handles_translation(self):
        torch.manual_seed(7);hr=torch.rand(2,3,24,48);lr=torch.roll(hr,(1,-1),(-2,-1));target=aligned_target(lr,hr)
        self.assertTrue(torch.allclose(target,lr[:,:,2:-2,2:-2]));self.assertLess(float(reconstruction_loss(lr,target).mean()),.0011)
    def test_sampler_coverage_and_reproducibility(self):
        sampler=GeometryBatchSampler.__new__(GeometryBatchSampler);sampler.seed=43;sampler.batch_size=128;sampler.buckets={(32,128):list(range(303)),(48,96):list(range(303,791)),(64,64):list(range(791,1025))};sampler.count=1025
        a=list(sampler);self.assertEqual(len(a),9);self.assertEqual(sorted(i for b in a for i in b),list(range(1025)));self.assertEqual(a,list(sampler));self.assertTrue(all(1<=len(b)<=128 for b in a))
    def test_geometry_depends_only_on_pixels(self):
        self.assertEqual(shape_for(40,40),(64,64));self.assertEqual(shape_for(240,40),(32,192));self.assertEqual(shape_for(2000,20),(32,384))
if __name__=='__main__':unittest.main()
