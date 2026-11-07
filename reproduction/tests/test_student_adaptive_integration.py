import unittest
import torch
from reproduction.textzoom.aligned.components import official_components,OfficialPairs,collate,flat_grad
from reproduction.textzoom.student_adaptive.controller import StudentAdaptiveController
from reproduction.common import ctc_model,ROOT
from reproduction.textzoom.train import digest,sequence_kd
from reproduction.textzoom.reliability import reliability
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.data import normalize
from reproduction.textzoom.transfer_control import install_gradient

class AdaptiveIntegrationTests(unittest.TestCase):
    def test_real_model_supervision_and_frozen_teacher(self):
        torch.set_num_threads(2);torch.manual_seed(12)
        model,loss,decoder,cfg=official_components();model.train();params=tuple(model.parameters())
        teacher,_,_=ctc_model('tiny',ROOT/'weights/tiny/best.pth');teacher.eval().requires_grad_(False);before=digest(teacher);cache={}
        teacher.decoder.fc.register_forward_hook(lambda m,i,o:cache.update(logits=o.detach()))
        data=OfficialPairs('train',seed=42,augment=False);batch=collate([data[0],data[0]])[0]
        with torch.no_grad():teacher(batch['hr'])
        weights,teacher_correct=reliability(cache['logits'],batch['word'],decoder.character,'confidence')
        out=model(batch['lr'],data=batch['labels']);sup=loss(out,[batch['lr']]+batch['labels'])['loss']
        logits=out['ctc_pred'];kd=(sequence_kd(logits,cache['logits'],4,torch.Generator().manual_seed(7),reduction='none')*weights).sum()/weights.sum().clamp_min(1e-12)
        student_correct=torch.tensor([normalize(p)==normalize(t) for p,t in zip(decode_logits(logits.detach(),decoder.character),batch['word'])])
        controller=StudentAdaptiveController();before_factor=controller.factor();grad_s=flat_grad(sup,params,True);grad_k=flat_grad(kd,params)
        mask=torch.cat([torch.full((v.numel(),),0. if n.startswith('decoder.gtc_decoder.') else 1.) for n,v in model.named_parameters()]);scale=min(1.,float((grad_s*mask).norm()/grad_k.norm().clamp_min(1e-20)))
        install_gradient(params,grad_s+before_factor*scale*grad_k)
        opt=torch.optim.SGD(params,lr=1e-5);old=digest(model);opt.step()
        teacher_only=int((teacher_correct.bool() & ~student_correct).sum());student_only=int((~teacher_correct.bool() & student_correct).sum());controller.observe(teacher_only,student_only,len(student_correct))
        self.assertTrue(torch.isfinite(sup+kd));self.assertNotEqual(old,digest(model));self.assertEqual(before,digest(teacher));self.assertTrue(all(p.grad is None for p in teacher.parameters()));self.assertEqual(controller.steps,1);self.assertTrue(.5<=controller.factor()<=1.)
if __name__=='__main__':unittest.main()
