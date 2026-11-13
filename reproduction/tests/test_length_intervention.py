import unittest
import torch
from reproduction.textzoom.train import sequence_kd
from reproduction.textzoom.length_intervention.loss import sequence_terms


class LengthInterventionTests(unittest.TestCase):
    def test_original_values_gradients_and_rng_are_exact(self):
        torch.manual_seed(39)
        student=torch.randn(3,9,5,requires_grad=True)
        teacher=torch.randn(3,9,5,requires_grad=True)
        a=torch.Generator().manual_seed(91);b=torch.Generator().manual_seed(91)
        expected=sequence_kd(student,teacher,4,a,reduction='none')
        historical,raw,stats=sequence_terms(student,teacher,4,b)
        self.assertTrue(torch.equal(expected,historical));self.assertTrue(torch.equal(a.get_state(),b.get_state()))
        left=torch.autograd.grad(expected.sum(),student,retain_graph=True)[0]
        right=torch.autograd.grad(historical.sum(),student,retain_graph=True)[0]
        self.assertTrue(torch.equal(left,right))
        self.assertIsNone(teacher.grad);self.assertEqual(stats['sampled_infeasible'],0)
        self.assertTrue(torch.isfinite(raw).all())

    def test_empty_teacher_targets_are_retained(self):
        student=torch.randn(2,5,3,requires_grad=True)
        teacher=torch.full((2,5,3),-10000.);teacher[:,:,0]=0
        historical,raw,stats=sequence_terms(student,teacher,4,torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(historical,raw));self.assertEqual(stats['sampled_empty'],8)
        self.assertTrue(torch.isfinite(torch.autograd.grad(raw.sum(),student)[0]).all())


if __name__=='__main__':unittest.main()
