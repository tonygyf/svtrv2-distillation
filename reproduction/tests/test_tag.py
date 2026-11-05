import unittest
import torch
from reproduction.textzoom.tag import advantage_gate,gated_mean,truth_nll,gate_totals,gate_metrics,decision
from reproduction.textzoom.reliability import weighted_mean

class TAGTests(unittest.TestCase):
    def test_gate_order_and_stable_extreme_scores(self):
        s=torch.tensor([2.,.2,1.,1000.,1001.,1000.])
        t=torch.tensor([.2,2.,1.,1001.,1000.,0.])
        gate=advantage_gate(s,t)
        expected=torch.tensor([1-torch.exp(torch.tensor(-1.8)),0.,0.,0.,1-torch.exp(torch.tensor(-1.)),1.])
        torch.testing.assert_close(gate,expected)
        self.assertTrue(((gate>=0)&(gate<=1)).all())
        with self.assertRaises(ValueError):advantage_gate(torch.tensor([torch.inf]),torch.ones(1))

    def test_identity_exact_loss_and_gradient(self):
        values=torch.tensor([1.,2.,4.],requires_grad=True);c=torch.tensor([.2,.5,.9],requires_grad=True)
        baseline=weighted_mean(values,c);tag=gated_mean(values,c,torch.ones(3))
        torch.testing.assert_close(tag,baseline,rtol=0,atol=0)
        torch.testing.assert_close(torch.autograd.grad(tag,values,retain_graph=True)[0],torch.autograd.grad(baseline,values)[0],rtol=0,atol=0)
        self.assertIsNone(c.grad)

    def test_gate_detached_and_denominator_unchanged(self):
        s=torch.tensor([2.,1.],requires_grad=True);t=torch.tensor([.2,.1],requires_grad=True)
        gate=advantage_gate(s,t);self.assertFalse(gate.requires_grad)
        values=torch.tensor([2.,4.],requires_grad=True);c=torch.tensor([.5,1.],requires_grad=True);g=torch.tensor([.5,0.],requires_grad=True)
        result=gated_mean(values,c,g);result.backward()
        self.assertAlmostEqual(float(result.detach()),1/3)
        torch.testing.assert_close(values.grad,torch.tensor([1/6,0.]))
        self.assertIsNone(g.grad);self.assertIsNone(c.grad);self.assertIsNone(s.grad);self.assertIsNone(t.grad)
        self.assertEqual(float(gated_mean(values,c,torch.zeros(2)).detach()),0.)
        self.assertEqual(float(gated_mean(values,torch.zeros(2),g).detach()),0.)

    def test_true_label_nll_and_infeasible_rejection(self):
        logits=torch.tensor([[[0.,1.],[1.,0.],[0.,1.]]],requires_grad=True)
        label=torch.tensor([[1,1]]);length=torch.tensor([2])
        # Only path 1,blank,1 emits repeated label in 3 frames.
        expected=-(logits.detach().log_softmax(-1)[0,[0,1,2],[1,0,1]].sum())/2
        torch.testing.assert_close(truth_nll(logits,label,length)[0],expected)
        self.assertFalse(truth_nll(logits,label,length).requires_grad)
        with self.assertRaises(ValueError):truth_nll(logits[:,:2],label,length)

    def test_epoch_correlation_and_constant_gate(self):
        g=torch.tensor([0.,.2,.5,.9]);c=torch.tensor([.1,.6,.7,.4])
        totals=gate_totals(g[:2],c[:2]);other=gate_totals(g[2:],c[2:])
        totals={k:totals[k]+other[k] for k in totals};metrics=gate_metrics(totals)
        self.assertAlmostEqual(metrics['gate_confidence_correlation'],float(torch.corrcoef(torch.stack([g,c]))[0,1]),places=6)
        self.assertEqual(metrics['gate_over_half_fraction'],.25)
        self.assertIsNone(gate_metrics(gate_totals(torch.ones(4),c))['gate_confidence_correlation'])

    def test_prespecified_decision_priority(self):
        self.assertEqual(decision(19.5,66.8),'repeat_candidate')
        self.assertEqual(decision(19.6,66.7),'borderline')
        self.assertEqual(decision(19.6,66.3),'stop')
        self.assertEqual(decision(19.91,67.),'stop')
        self.assertEqual(decision(19.4,66.5),'boundary_inconclusive')

if __name__=='__main__':unittest.main()
