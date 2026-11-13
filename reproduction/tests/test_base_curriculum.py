import unittest
import torch
from reproduction.estr.evaluate import score
from reproduction.textzoom.base_curriculum.train import course_input
from reproduction.textzoom.staged_aux.quality import auxiliary_input as original_forward
from reproduction.textzoom.endpoint_controls.quality import auxiliary_input as original_endpoint
from reproduction.textzoom.order_controls.quality import auxiliary_input as original_order
from reproduction.textzoom.reliability import weighted_mean


class MatchedCurriculumTests(unittest.TestCase):
    def test_original_courses_preserved(self):
        hr=torch.arange(2*3*32*128,dtype=torch.float32).reshape(2,3,32,128)/25000
        lr=hr.flip(-1);ids=['a','b']
        for epoch in [1,10,11,20,21,30]:
            for course in ['forward','reverse','hr-mr-hr']:
                value,counts,domain=course_input(hr,lr,epoch,3/16,course,ids)
                if course=='forward':expected,label=original_forward(hr,lr,epoch,3/16)
                else:
                    fn=original_order if course=='reverse' else original_endpoint
                    expected,_,label=fn(hr,lr,epoch,3/16,course,ids,{},None)
                self.assertTrue(torch.equal(value,expected));self.assertEqual(domain,label)
                self.assertEqual(sum(counts.values()),2)

    def test_batch_confidence_normalization(self):
        values=torch.tensor([2.,4.,8.],requires_grad=True);weights=torch.tensor([.2,.5,.9])
        reference=weighted_mean(values,weights)
        micro=(values[:1]*weights[:1]).sum()/weights.sum()+(values[1:]*weights[1:]).sum()/weights.sum()
        self.assertTrue(torch.allclose(reference,micro))
        self.assertTrue(torch.allclose(torch.autograd.grad(micro,values)[0],weights/weights.sum()))

    def test_estr_scoring_is_explicit(self):
        r=score('cafe','Cafe!')
        self.assertTrue(r['correct']);self.assertFalse(r['strict_correct']);self.assertFalse(r['lowercase_correct'])
        self.assertEqual(r['characters'],4);self.assertEqual(score('','abc')['edits'],3)
        with self.assertRaises(ValueError):score('x','!')


if __name__=='__main__':unittest.main()
