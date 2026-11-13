import itertools
import unittest
import torch
from reproduction.textzoom.moment_kd.loss import expected_length,moment_terms,sequence_terms


class MomentTests(unittest.TestCase):
    def test_exact_length_against_all_ctc_paths(self):
        logits=torch.tensor([[[.2,.5,-.1],[.1,-.4,.8],[.9,.3,-.5]]],requires_grad=True)
        p=logits.softmax(-1);exact=logits.sum()*0
        for path in itertools.product(range(3),repeat=3):
            length=sum(k!=0 and (t==0 or k!=path[t-1]) for t,k in enumerate(path))
            exact=exact+length*torch.stack([p[0,t,k] for t,k in enumerate(path)]).prod()
        actual=expected_length(logits).sum()
        torch.testing.assert_close(actual,exact)
        torch.testing.assert_close(torch.autograd.grad(actual,logits,retain_graph=True)[0],torch.autograd.grad(exact,logits)[0])

    def test_blanks_repeats_and_teacher_detached(self):
        paths=torch.tensor([[0,1,1,0,1],[2,2,2,2,2],[0,0,0,0,0]])
        logits=torch.nn.functional.one_hot(paths,3).float()*100
        torch.testing.assert_close(expected_length(logits),torch.tensor([2.,1.,0.]))
        s=torch.randn(2,4,3,requires_grad=True);t=torch.randn(2,7,3,requires_grad=True)
        loss,_,_=moment_terms(s,t);loss.sum().backward()
        self.assertTrue(torch.isfinite(s.grad).all());self.assertGreater(float(s.grad.norm()),0)
        self.assertIsNone(t.grad)

    def test_zero_moment_weight_recovers_original_gradient_and_rng(self):
        s=torch.randn(2,5,3,requires_grad=True);t=torch.randn(2,5,3)
        first=torch.Generator().manual_seed(42);second=torch.Generator().manual_seed(42)
        old,_,_=sequence_terms(s,t,4,first)
        replay,_,_=sequence_terms(s,t,4,second);moment,_,_=moment_terms(s,t)
        combined=1.*(replay+0.*moment)
        torch.testing.assert_close(old,combined,rtol=0,atol=0)
        torch.testing.assert_close(torch.autograd.grad(old.sum(),s,retain_graph=True)[0],torch.autograd.grad(combined.sum(),s)[0],rtol=0,atol=0)
        self.assertTrue(torch.equal(first.get_state(),second.get_state()))


if __name__=='__main__':unittest.main()
