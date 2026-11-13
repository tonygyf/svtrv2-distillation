import unittest
import torch
from reproduction.textzoom.conditional_kd.loss import better_targets,sequence_kd
from reproduction.textzoom.train import sequence_kd as historical


class ConditionalTests(unittest.TestCase):
    def test_selects_strictly_better_candidates_not_teacher_images(self):
        target=torch.tensor([[1,2,0],[1,3,0],[0,0,0],[1,2,0]])
        lengths=torch.tensor([2,2,0,2]);student=torch.tensor([[1,0,3],[1,0,2]])
        labels=torch.tensor([[1,2],[1,2]]);label_lengths=torch.tensor([2,2])
        gate,errors=better_targets(target,lengths,student,labels,label_lengths,2)
        self.assertEqual(errors,[1,0]);self.assertEqual(gate.tolist(),[[1.,0.],[0.,0.]])
        self.assertFalse(gate.requires_grad)

    def test_historical_mode_is_exact_in_value_gradient_and_rng(self):
        torch.manual_seed(7);s=torch.randn(2,5,4,requires_grad=True);t=torch.randn(2,5,4)
        g=torch.Generator().manual_seed(8);h=torch.Generator().manual_seed(8)
        a=historical(s,t,4,g,reduction='none')
        b,_=sequence_kd(s,t,torch.tensor([[1,2],[2,3]]),torch.tensor([2,2]),4,h,'historical')
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(torch.autograd.grad(a.sum(),s,retain_graph=True)[0],torch.autograd.grad(b.sum(),s)[0],rtol=0,atol=0)
        self.assertTrue(torch.equal(g.get_state(),h.get_state()))

    def test_correct_student_has_no_kd_gradient(self):
        paths=torch.tensor([[0,1,0,2,0]])
        s=(torch.nn.functional.one_hot(paths,3).float()*10).requires_grad_()
        t=torch.randn(1,5,3,requires_grad=True)
        loss,stats=sequence_kd(s,t,torch.tensor([[1,2]]),torch.tensor([2]),4,torch.Generator().manual_seed(9))
        self.assertEqual(loss.item(),0);self.assertEqual(stats['accepted_fraction'].item(),0)
        loss.sum().backward();self.assertEqual(float(s.grad.abs().sum()),0);self.assertIsNone(t.grad)


if __name__=='__main__':unittest.main()
