import unittest
import torch
from torch import nn
from reproduction.textzoom.staged_transfer import phase,domain,guidance_level,frozen_copy
class Checks(unittest.TestCase):
    def test_schedule_boundaries(self):
        self.assertEqual([phase(e) for e in [1,10,11,20,21,30]],[1,1,2,2,3,3])
        self.assertEqual([guidance_level('C-RelayKD',p) for p in [1,2,3]],[0,1,2]);self.assertEqual(guidance_level('C-FixedKD',3),0)
        with self.assertRaises(ValueError):phase(31)
    def test_domain_endpoints_and_shared_quality_stream(self):
        hr=torch.randn(2,3,32,128);lr=torch.randn_like(hr)
        self.assertIs(domain(hr,lr,0),hr);self.assertIs(domain(hr,lr,3),lr)
        self.assertEqual(domain(hr,lr,1).shape,hr.shape);self.assertEqual(domain(hr,lr,2).shape,hr.shape)
        self.assertFalse(torch.equal(domain(hr,lr,1),domain(hr,lr,2)))
        constant=torch.ones_like(hr)*.3;self.assertTrue(torch.allclose(domain(constant,lr,2),constant,atol=1e-6))
    def test_teacher_copy_is_independent_frozen_and_rng_neutral(self):
        model=nn.Sequential(nn.Linear(3,4),nn.BatchNorm1d(4),nn.Dropout(.5),nn.Linear(4,2)).train()
        model(torch.randn(8,3)).sum().backward();before=torch.get_rng_state();teacher=frozen_copy(model)
        self.assertTrue(torch.equal(torch.get_rng_state(),before));self.assertFalse(teacher.training)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in teacher.parameters()))
        copied={k:v.clone() for k,v in teacher.state_dict().items()};opt=torch.optim.AdamW(model.parameters(),lr=.1);opt.step()
        self.assertTrue(all(torch.equal(v,teacher.state_dict()[k]) for k,v in copied.items()))
        self.assertTrue(any(not torch.equal(v,model.state_dict()[k]) for k,v in copied.items()))
if __name__=='__main__':unittest.main()
