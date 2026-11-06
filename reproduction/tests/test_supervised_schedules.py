import unittest
import torch
from torch import nn
from reproduction.textzoom.supervised_schedules import phase,alpha,mix,configure,state_groups,group
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.encoder=nn.Sequential(nn.Linear(4,4),nn.BatchNorm1d(4),nn.Dropout(.5))
        self.decoder=nn.Module();self.decoder.w_atten_block=nn.Sequential(nn.Linear(4,4),nn.Dropout(.5));self.decoder.fc_kv=nn.Linear(4,4);self.decoder.char_token=nn.Parameter(torch.ones(4));self.decoder.fc=nn.Linear(4,2)
    def forward(self,x):return self.decoder.fc(self.decoder.fc_kv(self.decoder.w_atten_block(self.encoder(x)))+self.decoder.char_token)
class Checks(unittest.TestCase):
    def test_exact_boundaries(self):
        self.assertEqual([phase(i) for i in [0,1949,1950,2924,2925,3899]],[1,1,2,2,3,3])
        with self.assertRaises(ValueError):phase(3900)
    def test_curriculum_endpoints_and_validation_input(self):
        h=torch.randn(2,3,4,5);l=torch.randn_like(h)
        self.assertIs(mix(h,l,alpha(1)),h);self.assertIs(mix(h,l,alpha(30)),l)
        self.assertTrue(torch.allclose(mix(h,l,.5),(h+l)/2))
        self.assertAlmostEqual(alpha(15)-alpha(16),1/29)
        with self.assertRaises(ValueError):mix(h,l[:1],.5)
    def test_freeze_including_buffers_and_optimizer_momentum(self):
        torch.manual_seed(7);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.01,weight_decay=.1)
        for stage in [1,2,3]:
            configure(m,stage);before=state_groups(m)
            for _ in range(3):
                opt.zero_grad(set_to_none=True);m(torch.randn(8,4)).square().sum().backward();opt.step()
            after=state_groups(m)
            for g in ['encoder','aggregation','head']:
                active=stage==1 or (stage==2 and g!='encoder') or g=='head'
                self.assertEqual(before[g]!=after[g],active)
            self.assertTrue(m.decoder.training)
        expected={'encoder':3,'aggregation':6,'head':9}
        for n,p in m.named_parameters():self.assertEqual(int(opt.state[p]['step']),expected[group(n)])
if __name__=='__main__':unittest.main()
