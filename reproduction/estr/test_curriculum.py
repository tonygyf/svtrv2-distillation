import unittest
from copy import deepcopy

from reproduction.estr.curriculum import paired


class PairedESTRTests(unittest.TestCase):
    def setUp(self):
        self.control = [dict(sample_id=f'l{i:03}', ground_truth='abc', sha256=str(i),
                             characters=3, correct=True, edits=0) for i in range(60)]

    def test_paired_direction_and_denominator(self):
        candidate = deepcopy(self.control)
        self.control[0].update(correct=False, edits=3)
        candidate[1].update(correct=False, edits=1)
        delta = paired(candidate, self.control)
        self.assertEqual((delta['new_correct'], delta['lost_correct'], delta['word_gain_pp']), (1, 1, 0))
        self.assertEqual(delta['edit_reduction'], 2)
        self.assertAlmostEqual(delta['cer_improvement_pp'], 200 / 180)
        reverse = paired(self.control, candidate)
        self.assertEqual(reverse['edit_reduction'], -2)

    def test_reject_misaligned_or_different_labels(self):
        with self.assertRaises(AssertionError):
            paired(list(reversed(self.control)), self.control)
        candidate = deepcopy(self.control)
        candidate[0]['ground_truth'] = 'xyz'
        with self.assertRaises(AssertionError):
            paired(candidate, self.control)


if __name__ == '__main__':
    unittest.main()
