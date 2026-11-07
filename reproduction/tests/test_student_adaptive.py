import unittest
from reproduction.textzoom.student_adaptive.controller import StudentAdaptiveController

class StudentAdaptiveTests(unittest.TestCase):
    def test_one_step_lag_bounds_and_zero_evidence(self):
        c=StudentAdaptiveController(decay=0)
        self.assertEqual(c.factor(),1.)
        c.observe(0,0,10);self.assertEqual(c.factor(),1.)
        c.observe(8,0,10);self.assertEqual(c.factor(),1.)
        c.observe(0,8,10);self.assertEqual(c.factor(),.5)
        c.observe(2,2,10);self.assertEqual(c.factor(),.75)
    def test_state_resume_and_validation(self):
        a=StudentAdaptiveController();a.observe(2,4,10);a.observe(3,1,10)
        b=StudentAdaptiveController();b.load_state_dict(a.state_dict());self.assertEqual(a.factor(),b.factor())
        a.observe(1,2,5);b.observe(1,2,5);self.assertEqual(a.state_dict(),b.state_dict())
        with self.assertRaises(ValueError):a.observe(5,5,8)
        with self.assertRaises(ValueError):StudentAdaptiveController(decay=.9).load_state_dict(a.state_dict())
if __name__=='__main__':unittest.main()
