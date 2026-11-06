import unittest
import torch
from reproduction.textzoom.stagewise_e3b import stagewise_input

class Checks(unittest.TestCase):
    def test_fixed_stage_boundaries(self):
        hr=torch.randn(2,3,32,128);lr=torch.randn_like(hr)
        for epoch in [1,10]:self.assertIs(stagewise_input(hr,lr,epoch),hr)
        for epoch in [21,30]:self.assertIs(stagewise_input(hr,lr,epoch),lr)
        for epoch in [11,20]:
            mid=stagewise_input(hr,lr,epoch);self.assertEqual(mid.shape,hr.shape);self.assertLessEqual(float(mid.abs().max()),1)
        with self.assertRaises(ValueError):stagewise_input(hr,lr,31)
    def test_constant_images_survive_MR(self):
        hr=torch.ones(2,3,32,128)*.3
        self.assertTrue(torch.allclose(stagewise_input(hr,hr,11),hr,atol=1e-6))
if __name__=='__main__':unittest.main()
