import unittest
import torch
from reproduction.textzoom.train_attribution import controlled_gradients, schedule

class AttributionControlTests(unittest.TestCase):
    def test_schedule_and_cap_remove_only_projection(self):
        c=torch.tensor([1.,0.]);k=torch.tensor([-4.,3.])
        cap,m=controlled_gradients(c,k,1.,'capped',1.)
        self.assertTrue(torch.allclose(cap,c+k/5))
        self.assertLess(m['gradient_cosine_after'],0)
        full,m=controlled_gradients(c,k,1.,'adaptive',1.)
        self.assertTrue(torch.allclose(full,torch.tensor([1.,1.])))
        self.assertAlmostEqual(m['gradient_cosine_after'],0)
        self.assertEqual(schedule('capped',1000,130),schedule('adaptive',1000,130))

    def test_plain_schedule_has_no_gradient_constraints(self):
        c=torch.tensor([1.,0.]);k=torch.tensor([-4.,3.])
        update,m=controlled_gradients(c,k,.5,'progressive',1.)
        self.assertTrue(torch.equal(update,c+.5*k))
        self.assertEqual(m['gradient_balance'],1.)
        for policy in ['progressive','capped','adaptive']:
            update,_=controlled_gradients(c,k,0.,policy,1.)
            self.assertTrue(torch.equal(update,c))

if __name__=='__main__':unittest.main()
