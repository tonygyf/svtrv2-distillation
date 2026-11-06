import unittest
import torch
from reproduction.textzoom.transfer_control import kd_schedule, blend_gradients, StudentMonitor


class Checks(unittest.TestCase):
    def test_schedule_and_baseline(self):
        self.assertEqual(kd_schedule('supervised', 200, 130), (0., 0))
        self.assertEqual(kd_schedule('e3b', 129, 130), (1., 0))
        self.assertEqual(kd_schedule('adaptive', 649, 130), (0., 1))
        self.assertGreater(kd_schedule('adaptive', 650, 130)[0], 0)
        self.assertEqual(kd_schedule('adaptive', 1949, 130), (1., 2))
        self.assertEqual(kd_schedule('adaptive', 3249, 130), (1., 3))
        self.assertEqual(kd_schedule('adaptive', 3899, 130), (0., 4))

    def test_conflicting_teacher_cannot_reverse_raw_CTC_direction(self):
        c = torch.tensor([1., 0.]); k = torch.tensor([-3., 4.])
        update, metrics = blend_gradients(c, k, 1.)
        self.assertTrue(torch.allclose(update, torch.tensor([1., 1.])))
        self.assertEqual(metrics['gradient_conflict'], 1)
        self.assertAlmostEqual(metrics['gradient_cosine_after'], 0.)
        self.assertLessEqual(metrics['kd_update_norm'], metrics['ctc_grad_norm'] + 1e-6)

    def test_zero_teacher_zero_CTC_and_zero_schedule_are_finite(self):
        c=torch.tensor([1.,2.]); zero=torch.zeros(2)
        for g, k, w in [(c,zero,1.),(zero,c,1.),(c,-c,1.),(c,-c,0.)]:
            result, _ = blend_gradients(g,k,w)
            self.assertTrue(torch.isfinite(result).all())
            self.assertTrue(torch.equal(result,g))

    def test_unprojected_policy_matches_sum(self):
        c=torch.tensor([1.,2.]); k=torch.tensor([-3.,4.])
        result, _ = blend_gradients(c,k,.3,adaptive=False)
        self.assertTrue(torch.equal(result,c+.3*k))

    def test_monitor_resume(self):
        a=StudentMonitor();a.update(2.,.1);a.update(1.,.6)
        b=StudentMonitor();b.load_state_dict(a.state_dict())
        self.assertEqual(a.update(.5,.8),b.update(.5,.8))

if __name__=='__main__':unittest.main()
