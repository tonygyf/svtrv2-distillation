import unittest
import numpy as np
from reproduction.analysis.blank_audit.core import fit_offset, transcript, score


class BlankCalibrationTest(unittest.TestCase):
    def test_nonmonotone_decoded_length(self):
        chars = ['blank', 'a']
        case = dict(nonblank=np.array([1, 1, 1]), margin=np.array([-1., .5, -1.]))
        self.assertEqual(transcript(**case, b=0, characters=chars), 'aa')
        self.assertEqual(transcript(**case, b=1, characters=chars), 'a')
        result = fit_offset([case], chars, 1)
        self.assertTrue(result['exact_match'])
        self.assertGreater(result['b'], .5)

    def test_exact_scan_tie_and_boundary(self):
        chars = ['blank', 'A', '!', 'b']
        cases = [dict(nonblank=np.array([1, 2, 3]), margin=np.array([0., .3, 10.]))]
        result = fit_offset(cases, chars, 1)
        self.assertTrue(result['exact_match'])
        self.assertGreater(result['b'], 0)
        self.assertLess(result['b'], .3)
        self.assertEqual(transcript(**cases[0], b=0, characters=chars), '')

    def test_zero_is_preferred_if_already_matched(self):
        c = dict(nonblank=np.array([1]), margin=np.array([-1.]))
        self.assertEqual(fit_offset([c], ['blank', 'a'], 1)['b'], 0)
        self.assertEqual(score('x', 'abc', 'ac')['deletions'], 1)


if __name__ == '__main__': unittest.main()
