import unittest
from unittest.mock import patch
import torch
from reproduction.textzoom.train import sequence_kd
from reproduction.textzoom.evaluate import decode_logits
class TextZoomChecks(unittest.TestCase):
    def test_ctc_sequence_distillation_sums_paths_not_frames(self):
        student=torch.tensor([[[.3,1.2],[.8,-.4]]],requires_grad=True)
        teacher=torch.zeros(1,2,2,requires_grad=True)
        draws=torch.tensor([[0,0,1,1],[0,1,0,1]])
        with patch('torch.multinomial',return_value=draws):
            loss=sequence_kd(student,teacher,4,torch.Generator())
        p=student.softmax(-1)[0];empty=p[0,0]*p[1,0];text=1-empty
        expected=-.25*empty.log()-.75*text.log()
        torch.testing.assert_close(loss,expected);loss.backward()
        self.assertIsNone(teacher.grad);self.assertTrue(torch.isfinite(student.grad).all());self.assertGreater(student.grad.abs().sum().item(),0)
    def test_reliability_reducer_preserves_scale_and_zero_gate(self):
        from reproduction.textzoom.reliability import weighted_mean
        values=torch.tensor([2.,4.],requires_grad=True);weights=torch.tensor([.2,.2],requires_grad=True)
        loss=weighted_mean(values,weights);torch.testing.assert_close(loss,values.mean());loss.backward()
        self.assertIsNone(weights.grad);torch.testing.assert_close(values.grad,torch.tensor([.5,.5]))
        values.grad=None;zero=weighted_mean(values,torch.zeros(2));zero.backward()
        self.assertEqual(zero.item(),0.);torch.testing.assert_close(values.grad,torch.zeros(2))
    def test_ctc_confidence_and_correctness_use_transcripts(self):
        from reproduction.textzoom.reliability import sequence_confidence,reliability
        logits=torch.tensor([[[0.,1.],[0.,1.]]],requires_grad=True)
        confidence=sequence_confidence(logits);expected=1-logits.softmax(-1)[0,:,0].prod()
        torch.testing.assert_close(confidence[0],expected);self.assertFalse(confidence.requires_grad)
        gate,correct=reliability(logits,['A'],['blank','a'],'correct')
        self.assertEqual(gate.item(),1.);self.assertEqual(correct.item(),1.)
        gate,_=reliability(logits,['b'],['blank','a'],'correct');self.assertEqual(gate.item(),0.)
        empty=sequence_confidence(torch.tensor([[[1.,0.],[1.,0.]]]))
        torch.testing.assert_close(empty[0],torch.tensor([1.,0.]).softmax(0)[0]**2)
    def test_confidence_weights_do_not_depend_on_ground_truth(self):
        from reproduction.textzoom.reliability import reliability
        logits=torch.tensor([[[0.,1.],[0.,1.]]])
        a,correct_a=reliability(logits,['a'],['blank','a'],'confidence')
        b,correct_b=reliability(logits,['different'],['blank','a'],'confidence')
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertEqual(correct_a.item(),1.);self.assertEqual(correct_b.item(),0.)
    def test_per_image_sequence_kd_preserves_original_reduction(self):
        student=torch.randn(2,3,3,requires_grad=True);teacher=torch.randn(2,3,3,requires_grad=True)
        a=sequence_kd(student,teacher,4,torch.Generator().manual_seed(3))
        b=sequence_kd(student,teacher,4,torch.Generator().manual_seed(3),reduction='none').mean()
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    def test_three_seed_summary_keeps_checkpoint_selection_separate(self):
        from reproduction.textzoom.summarize_e3_repeat import aggregate
        rows=[]
        for code in ['E1','E2','E3-A','E3-B']:
            for index,seed in enumerate([42,43,44]):
                rows.append({'code':code,'seed':seed,'last_accuracy_percent':70.+index,'last_cer_percent':20.-index,'best_accuracy_percent':90.+index,'best_cer_percent':10.-index,'last5_accuracy_percent':60.+index,'last5_cer_percent':None})
        result=aggregate(rows)
        selected=next(r for r in result if r['code']=='E3-A' and r['checkpoint_kind']=='last')
        self.assertEqual(selected['accuracy_percent_mean'],71.);self.assertEqual(selected['accuracy_percent_std'],1.)
        self.assertEqual(selected['n_seeds'],3)
        self.assertIsNone(next(r for r in result if r['code']=='E1' and r['checkpoint_kind']=='last5')['cer_percent_mean'])
    def test_transfer_alignment_and_wrong_teacher_can_have_both_effects(self):
        from reproduction.textzoom.analyze_transfer import aligned,compare
        self.assertEqual(aligned('aab','axab'),(['a','a','b'],1))
        teacher={'a':{'gt':'cat','pred':'cot'},'b':{'gt':'dog','pred':'dig'}}
        baseline={'a':{'gt':'cat','pred':'cat'},'b':{'gt':'dog','pred':'dug'}}
        candidate={'a':{'gt':'cat','pred':'cot'},'b':{'gt':'dog','pred':'dog'}}
        result=compare(teacher,baseline,candidate,42)
        self.assertEqual(result['groups']['teacher_wrong']['gains'],1)
        self.assertEqual(result['groups']['teacher_wrong']['harms'],1)
        self.assertEqual(result['same_teacher_wrong_word_harms'],1)
    def test_ctc_decode_repeated_characters_and_blank(self):
        logits=torch.nn.functional.one_hot(torch.tensor([[1,1,0,1,2,2]]),3).float()
        self.assertEqual(decode_logits(logits,['blank','a','b']),['aab'])
if __name__=='__main__':unittest.main()
