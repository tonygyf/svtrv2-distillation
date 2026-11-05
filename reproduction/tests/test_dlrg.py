"""Exact tiny CTC enumeration and student-only occurrence distillation gradients."""
import itertools,unittest
import torch
import torch.nn.functional as F
from reproduction.textzoom.dlrg import state_posteriors,greedy_targets,character_loss,occurrence_distributions
from reproduction.textzoom.reliability import sequence_confidence,weighted_mean
from reproduction.textzoom.train import sequence_kd

class DLRGTests(unittest.TestCase):
    def test_exact_occurrence_posterior(self):
        torch.manual_seed(71)
        for target in [[],[1],[1,1],[1,2]]:
            logits=torch.randn(1,4,3)
            labels=torch.tensor([target or [0]])
            sizes=torch.tensor([len(target)])
            posterior,logz=state_posteriors(logits,labels,sizes)
            states=[0]
            for token in target:states.extend([token,0])
            mass=torch.zeros(4,len(states));z=0.
            probs=logits.softmax(-1)[0]
            for path in itertools.product(range(len(states)),repeat=4):
                if path[0] not in ([0,1] if target else [0]):continue
                if path[-1] not in ([len(states)-2,len(states)-1] if target else [0]):continue
                if any(not (v==u or v==u+1 or (v==u+2 and states[v]!=0 and states[v]!=states[u])) for u,v in zip(path,path[1:])):continue
                weight=torch.prod(torch.stack([probs[t,states[s]] for t,s in enumerate(path)]))
                z+=weight
                for t,s in enumerate(path):mass[t,s]+=weight
            torch.testing.assert_close(logz.exp()[0],z,rtol=1e-5,atol=1e-7)
            torch.testing.assert_close(posterior[0],mass/z,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(posterior.sum(-1),torch.ones(1,4))
            nll=F.ctc_loss(logits.log_softmax(-1).transpose(0,1),labels,torch.tensor([4]),sizes,reduction='none')
            torch.testing.assert_close(logz,-nll)

    def test_mixed_lengths_and_repeats(self):
        logits=torch.randn(3,6,4)
        labels=torch.tensor([[1,1,2],[2,0,0],[0,0,0]])
        sizes=torch.tensor([3,1,0])
        posterior,logz=state_posteriors(logits,labels,sizes)
        nll=F.ctc_loss(logits.log_softmax(-1).transpose(0,1),labels,torch.tensor([6]*3),sizes,reduction='none')
        torch.testing.assert_close(logz,-nll)
        torch.testing.assert_close(posterior.sum(-1),torch.ones(3,6))
        self.assertTrue((posterior[2,:,1:]==0).all())
        with self.assertRaises(ValueError):state_posteriors(logits[:1,:2],labels[:1],sizes[:1])

    def test_different_time_axes_and_detached_weights(self):
        teacher=torch.full((2,5,4),-2.,requires_grad=True)
        with torch.no_grad():
            teacher[:,0,1]=4;teacher[:,1,0]=4;teacher[:,2,1]=4;teacher[:,3,2]=4;teacher[:,4,0]=4
        student=torch.randn(2,8,4,requires_grad=True)
        sample_weights=torch.tensor([.4,.9],requires_grad=True)
        loss,stats=character_loss(student,teacher,sample_weights)
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and loss>0)
        self.assertTrue(torch.isfinite(student.grad).all() and student.grad.abs().sum()>0)
        self.assertIsNone(teacher.grad);self.assertIsNone(sample_weights.grad)
        self.assertEqual(float(stats['character_valid_fraction']),1.)
        target,lengths=greedy_targets(teacher)
        self.assertEqual(lengths.tolist(),[3,3]);self.assertEqual(target[0,:3].tolist(),[1,1,2])
        same,_=character_loss(teacher.detach().clone().requires_grad_(),teacher.detach(),sample_weights.detach())
        self.assertLess(abs(float(same.detach())),1e-6)

    def test_empty_infeasible_and_zero_weight(self):
        teacher=torch.full((1,5,3),-8.);teacher[:,:,0]=8
        student=torch.randn(1,2,3,requires_grad=True)
        loss,stats=character_loss(student,teacher,torch.ones(1));loss.backward()
        self.assertEqual(float(loss.detach()),0.);self.assertTrue((student.grad==0).all())
        teacher[0,:,0]=-8;teacher[0,::2,1]=8;teacher[0,1::2,0]=8
        loss,stats=character_loss(student,teacher,torch.ones(1))
        self.assertEqual(float(stats['student_infeasible_fraction']),1.);self.assertEqual(float(loss.detach()),0.)
        student=torch.randn(1,6,3,requires_grad=True)
        loss,_=character_loss(student,teacher,torch.zeros(1));loss.backward()
        self.assertEqual(float(loss.detach()),0.);self.assertTrue(torch.isfinite(student.grad).all())

    def test_sample_term_matches_e3b_and_gradient(self):
        torch.manual_seed(4)
        teacher=torch.randn(2,6,4)
        student=torch.randn(2,6,4,requires_grad=True)
        a=sequence_kd(student,teacher,4,torch.Generator().manual_seed(7),reduction='none')
        weights=sequence_confidence(teacher)
        old=weighted_mean(a,weights)
        grad=torch.autograd.grad(old,student,retain_graph=True)[0]
        new=old+0*student.sum()
        torch.testing.assert_close(new,old,rtol=0,atol=0)
        torch.testing.assert_close(torch.autograd.grad(new,student)[0],grad,rtol=0,atol=0)

    def test_aggregation_gradient_with_fixed_posterior(self):
        torch.manual_seed(8)
        logits=torch.randn(1,5,3,requires_grad=True)
        targets=torch.tensor([[1,2]]);sizes=torch.tensor([2])
        posterior,_=state_posteriors(logits,targets,sizes)
        weights=posterior[:,:,1::2];weights=weights/weights.sum(1,keepdim=True)
        expected=torch.einsum('btl,btc->blc',weights,logits.softmax(-1))
        actual=occurrence_distributions(logits,targets,sizes)
        torch.testing.assert_close(actual,expected)
        probe=torch.randn_like(actual)
        g1=torch.autograd.grad((actual*probe).sum(),logits,retain_graph=True)[0]
        g2=torch.autograd.grad((expected*probe).sum(),logits)[0]
        torch.testing.assert_close(g1,g2)

if __name__=='__main__':unittest.main()
