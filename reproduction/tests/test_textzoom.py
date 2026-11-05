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
