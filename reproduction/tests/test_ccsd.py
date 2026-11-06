import itertools,math,unittest
from collections import defaultdict
import numpy as np
import torch
from reproduction.textzoom.ccsd import prefix_beam,log_prob,margin_loss,valid_negative

def collapse(path):return tuple(c for i,c in enumerate(path) if c and (i==0 or path[i-1]!=c))
class Checks(unittest.TestCase):
    def test_beam_matches_exact_path_enumeration_with_repeats(self):
        p=np.array([[.25,.6,.15],[.5,.35,.15],[.2,.6,.2],[.25,.2,.55]])
        exact=defaultdict(float)
        for path in itertools.product(range(3),repeat=4):exact[collapse(path)]+=math.prod(p[t,c] for t,c in enumerate(path))
        beam=dict(prefix_beam(np.log(p),width=200,token_topk=2))
        for text,prob in exact.items():self.assertAlmostEqual(math.exp(beam[text]),prob,places=10)
    def test_ctc_sequence_scores_match_enumeration(self):
        logits=torch.tensor([[[.1,1.,-.2],[1.,.1,-.2],[.2,1.,0.],[.1,.4,.9]]],requires_grad=True)
        target=torch.tensor([[1,1]]);length=torch.tensor([2]);score=log_prob(logits,target,length)
        probs=logits.detach().softmax(-1)[0].numpy();mass=sum(math.prod(probs[t,c] for t,c in enumerate(path)) for path in itertools.product(range(3),repeat=4) if collapse(path)==(1,1))
        self.assertAlmostEqual(float(score.detach().exp()),mass,places=6);(-score).backward();self.assertTrue(torch.isfinite(logits.grad).all())
    def test_normalized_duplicates_and_infeasible_negatives_rejected(self):
        chars=set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!')
        self.assertFalse(valid_negative('Modern!','modern',32,chars));self.assertFalse(valid_negative('mod ern','modern',32,chars));self.assertTrue(valid_negative('modem','modern',32,chars));self.assertFalse(valid_negative('aa','a',2,chars));self.assertFalse(valid_negative('zzzzzz','modern',32,chars))
    def test_zero_matching_margins_and_detached_targets(self):
        logits=torch.tensor([[[0.,2.,1.],[2.,0.,0.],[0.,2.,1.]]],requires_grad=True);gt=torch.tensor([[1]]);lengths=torch.tensor([1]);neg=torch.tensor([[2]]);owners=torch.tensor([0])
        target=(log_prob(logits,gt,lengths)-log_prob(logits,neg,lengths)).detach().requires_grad_()
        loss,stats=margin_loss(logits,gt,lengths,neg,lengths,owners,target);loss.backward();self.assertAlmostEqual(float(loss.detach()),0.,places=7);self.assertIsNone(target.grad)
        other=logits.detach().clone().requires_grad_();loss,_=margin_loss(other,gt,lengths,neg,lengths,owners,target+1);loss.backward();self.assertGreater(float(other.grad.abs().sum()),0.)
    def test_missing_candidates_keep_zero_loss_and_batch_denominator(self):
        logits=torch.randn(2,4,3,requires_grad=True);gt=torch.tensor([[1],[1]]);length=torch.tensor([1,1]);neg=torch.tensor([[2]]);owner=torch.tensor([0]);nlen=torch.tensor([1]);target=torch.tensor([0.])
        batch,_=margin_loss(logits,gt,length,neg,nlen,owner,target);single,_=margin_loss(logits[:1],gt[:1],length[:1],neg,nlen,owner,target);self.assertTrue(torch.allclose(batch,single/2))
        z,_=margin_loss(logits,gt,length,torch.zeros(0,1,dtype=torch.long),torch.zeros(0,dtype=torch.long),torch.zeros(0,dtype=torch.long),torch.zeros(0));z.backward();self.assertEqual(float(logits.grad.abs().sum()),0.)
if __name__=='__main__':unittest.main()
