import itertools
import unittest
import torch
from reproduction.textzoom.kdltr.loss import KDAdapter, alignment, beam_revision, contrastive


class KDLTRTests(unittest.TestCase):
    def test_beam_matches_exhaustive_paths_and_keeps_probabilities(self):
        p=torch.tensor([[[.8,.2],[.6,.4]]]);lengths=torch.tensor([2])
        revised,enabled=beam_revision(p,lengths,topk=4,width=2,alpha=.2,threshold=.1)
        expected=torch.zeros_like(p)
        for path in itertools.product(range(2),repeat=2):
            mass=p[0,0,path[0]]*p[0,1,path[1]]
            for t,k in enumerate(path):expected[0,t,k]+=mass
        torch.testing.assert_close(revised,.8*p+.2*expected)
        torch.testing.assert_close(revised.sum(-1),torch.ones(1,2))
        self.assertEqual(enabled.item(),1.)
        untouched,enabled=beam_revision(p,lengths,threshold=.99)
        torch.testing.assert_close(untouched,p);self.assertEqual(enabled.item(),0.)

    def test_info_nce_prefers_matched_character_pairs(self):
        features=torch.eye(4,requires_grad=True)
        good=contrastive(features,features.detach())
        bad=contrastive(features,features.detach().roll(1,0))
        self.assertLess(good.item(),bad.item());good.backward()
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_different_ctc_times_repeated_characters_and_frozen_teacher(self):
        torch.manual_seed(4)
        targets=torch.tensor([[1,1],[1,2]]);sizes=torch.tensor([2,2])
        student={k:v.requires_grad_() for k,v in dict(logits=torch.randn(2,7,5),semantic=torch.randn(2,7,3),visual=torch.randn(2,3,2,7)).items()}
        # Visual geometry is matched; semantic time axes may be different.
        teacher={k:v.requires_grad_() for k,v in dict(logits=torch.randn(2,9,5),semantic=torch.randn(2,9,4),visual=torch.randn(2,4,2,7)).items()}
        # Visual mask lives on width7; teacher CTC width9 must be rejected, not interpolated.
        teacher['attention']=torch.ones(2,2,7)/2
        adapter=KDAdapter(3,4)
        # Test separate alignments explicitly, then a native matched geometry transfer.
        sw=alignment(student['logits'],targets,sizes);tw=alignment(teacher['logits'],targets,sizes)
        self.assertEqual(sw.shape,(2,7,2));self.assertEqual(tw.shape,(2,9,2))
        torch.testing.assert_close(sw.sum(1),torch.ones(2,2),atol=1e-5,rtol=1e-5)
        teacher['logits']=torch.randn(2,7,5,requires_grad=True);teacher['semantic']=torch.randn(2,7,4,requires_grad=True)
        result=adapter(student,teacher,targets,sizes)
        sum(result[k] for k in ['visual','semantic','soft']).backward()
        self.assertGreater(student['logits'].grad.norm().item(),0.)
        self.assertGreater(student['visual'].grad.norm().item(),0.)
        self.assertTrue(all(v.grad is None for v in teacher.values()))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in adapter.parameters()))

    def test_infeasible_ctc_keeps_supervised_path_available(self):
        s=dict(logits=torch.randn(1,1,3,requires_grad=True));t=dict(logits=torch.randn(1,1,3))
        result=KDAdapter(3,3)(s,t,torch.tensor([[1,1]]),torch.tensor([2]))
        self.assertEqual(result['valid_fraction'].item(),0.)
        result['soft'].backward();self.assertIsNotNone(s['logits'].grad)

if __name__=='__main__':unittest.main()
