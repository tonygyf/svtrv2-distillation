import unittest
import numpy as np
import torch
from reproduction.textzoom.feature_distillation import per_image_cosine,weighted_feature_loss
from reproduction.textzoom.paired_comparison import intervals

class FeatureChecks(unittest.TestCase):
    def test_grid_matches_flattened_tokens(self):
        torch.manual_seed(3);s=torch.randn(2,5,3,7);t=torch.randn_like(s)
        a=per_image_cosine(s,t);b=per_image_cosine(s.flatten(2).transpose(1,2),t.flatten(2).transpose(1,2))
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(per_image_cosine(s,3*s),torch.zeros(2),atol=1e-6,rtol=0)
    def test_teacher_and_weights_frozen_student_updated(self):
        s=torch.randn(2,5,3,7,requires_grad=True);t=torch.randn(2,5,2,4,requires_grad=True);w=torch.tensor([.4,.9],requires_grad=True)
        loss=weighted_feature_loss(s,t,w);loss.backward()
        self.assertTrue(torch.isfinite(s.grad).all() and s.grad.abs().sum()>0)
        self.assertIsNone(t.grad);self.assertIsNone(w.grad)
        self.assertTrue(0<=float(loss.detach())<=2)
    def test_sequence_resize_and_bad_channels(self):
        s=torch.randn(2,7,5,requires_grad=True);t=torch.randn(2,4,5)
        loss=weighted_feature_loss(s,t,torch.ones(2));loss.backward();self.assertTrue(torch.isfinite(s.grad).all())
        with self.assertRaises(ValueError):per_image_cosine(s,torch.randn(2,7,6))
    def test_zero_weights(self):
        s=torch.randn(2,7,5,requires_grad=True)
        loss=weighted_feature_loss(s,torch.randn_like(s),torch.zeros(2));loss.backward()
        self.assertEqual(float(loss.detach()),0.);self.assertTrue((s.grad==0).all())
    def test_paired_pooled_cer_and_identical_models(self):
        lengths=np.array([1,9]);e=np.array([[1.,0.],[0.,1.]]);w=np.array([[1.,0.],[0.,1.]])
        r=intervals(e,w,lengths,resamples=200)
        self.assertEqual(r['cer_improvement_pp'],10.);self.assertEqual(r['word_improvement_pp'],50.)
        z=intervals(np.zeros((3,5)),np.zeros((3,5)),np.ones(5),resamples=200)
        self.assertEqual(z['conditional_image_ci95']['cer'],[0.,0.]);self.assertEqual(z['crossed_seed_image_ci95']['cer'],[0.,0.])
    def test_empty_normalized_labels_preserved(self):
        r=intervals(np.array([[1.,0.,0.]]),np.zeros((1,3)),np.array([0,1,9]),resamples=300)
        self.assertEqual(r['n_images'],3);self.assertEqual(r['cer_improvement_pp'],10.)
        self.assertTrue(np.isfinite(r['conditional_image_ci95']['cer']).all())
    def test_crossed_interval_includes_seed_variation(self):
        e=np.array([np.ones(20),-np.ones(20)]);w=np.zeros_like(e)
        r=intervals(e,w,np.ones(20),resamples=500)
        self.assertEqual(r['conditional_image_ci95']['cer'],[0.,0.])
        self.assertLess(r['crossed_seed_image_ci95']['cer'][0],0);self.assertGreater(r['crossed_seed_image_ci95']['cer'][1],0)

if __name__=='__main__':unittest.main()
