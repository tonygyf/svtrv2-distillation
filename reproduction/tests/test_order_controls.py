import unittest
import numpy as np
import torch
from reproduction.textzoom.order_controls.quality import balanced_schedule,auxiliary_input
class OrderControlTests(unittest.TestCase):
    def test_exact_per_image_exposure_without_global_rng(self):
        before=np.random.get_state();tbefore=torch.get_rng_state();ids=['a','b','c']
        lookup,table=balanced_schedule(ids,42);other=balanced_schedule(ids,42)[1]
        self.assertTrue(np.array_equal(table,other));self.assertTrue(np.array_equal(before[1],np.random.get_state()[1]));self.assertTrue(torch.equal(tbefore,torch.get_rng_state()))
        self.assertTrue(all(np.all((table==i).sum(1)==10) for i in range(3)))
    def test_reverse_and_mixed_preserve_primary_and_shape(self):
        hr=torch.rand(3,3,32,128,generator=torch.Generator().manual_seed(1));lr=hr*.4;original=lr.clone();ids=['a','b','c'];lookup,table=balanced_schedule(ids,42)
        for e in [1,10,11,20,21,30]:
            a,c,d=auxiliary_input(hr,lr,e,.1875,'reverse',ids,lookup,table)
            self.assertEqual(d,'LR' if e<=10 else 'MR' if e<=20 else 'HR');self.assertEqual(sum(c.values()),3)
        totals={k:0 for k in ['HR','MR','LR']}
        for e in range(1,31):
            a,c,d=auxiliary_input(hr,lr,e,.1875,'mixed',ids,lookup,table);self.assertEqual(a.shape,lr.shape)
            for k in totals:totals[k]+=c[k]
        self.assertEqual(totals,dict(HR=30,MR=30,LR=30));self.assertTrue(torch.equal(lr,original))
if __name__=='__main__':unittest.main()
