import unittest
import torch
from reproduction.textzoom.aligned.components import official_components,OfficialPairs,collate,optimizer_for,flat_grad
from reproduction.common import ctc_model
from reproduction.textzoom.train import digest

class OfficialTrainingTests(unittest.TestCase):
    def test_restored_model_matches_inference_and_trains_sgm(self):
        torch.set_num_threads(2)
        model,loss,dec,cfg=official_components();ref,_,_=ctc_model('tiny','weights/tiny/best.pth')
        ds=OfficialPairs('train',augment=False);group=collate([ds[0],ds[0]])[0]
        model.eval();ref.eval()
        with torch.no_grad():self.assertTrue(torch.equal(model(group['lr']),ref(group['lr'])))
        model.train();before=digest(model.decoder.gtc_decoder)
        output=model(group['lr'],data=group['labels']);values=loss(output,[group['lr']]+group['labels'])
        self.assertTrue(torch.allclose(values['loss'],.1*values['ctc_loss']+values['gtc_loss']))
        opt,_=optimizer_for(model,cfg,30,130);values['loss'].backward();opt.step()
        self.assertNotEqual(before,digest(model.decoder.gtc_decoder))
        self.assertEqual(sorted(g['weight_decay'] for g in opt.param_groups),[0.,.05])
    def test_augmentation_is_reproducible(self):
        ds=OfficialPairs('train',seed=42,augment=True)
        for index in [0,13,100]:
            a=ds[index];b=ds[index];self.assertTrue(torch.equal(a['lr'],b['lr']))
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a['labels'],b['labels'])))
    def test_unused_sgm_kd_gradients_are_zero(self):
        a=torch.nn.Parameter(torch.ones(2));b=torch.nn.Parameter(torch.ones(3))
        g=flat_grad(a.square().sum(),(a,b));self.assertTrue(torch.equal(g,torch.tensor([2.,2.,0.,0.,0.])))
if __name__=='__main__':unittest.main()
