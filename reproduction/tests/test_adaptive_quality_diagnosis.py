import unittest
from reproduction.textzoom.diagnose_adaptive_quality import optimal_edit_bounds,summarize_group,edit_reduction_bounds
from reproduction.textzoom.aq_repeat_analysis import pause_mapping

class DiagnosisTests(unittest.TestCase):
    def test_character_gain_does_not_override_word_regression(self):
        self.assertTrue(pause_mapping(dict(cer_improved_seeds=3,word_improvement_pp=-.1)))
        self.assertTrue(pause_mapping(dict(cer_improved_seeds=2,word_improvement_pp=.5)))
        self.assertFalse(pause_mapping(dict(cer_improved_seeds=3,word_improvement_pp=.1)))
        self.assertFalse(pause_mapping(dict(cer_improved_seeds=3,word_improvement_pp=-1e-16)))
    def test_identical_predictions_cannot_create_a_spurious_type_change(self):
        self.assertEqual(edit_reduction_bounds('ab','ba','ba'),dict(replace=[0,0],delete=[0,0],insert=[0,0]))
    def test_equally_optimal_edit_paths_have_different_error_types(self):
        r=optimal_edit_bounds('ab','ba');self.assertEqual(r['distance'],2)
        self.assertEqual(r['replace'],[0,2]);self.assertEqual(r['delete'],[0,1]);self.assertEqual(r['insert'],[0,1])
    def test_identical_and_empty_strings(self):
        self.assertEqual(optimal_edit_bounds('cat','cat')['distance'],0)
        self.assertEqual(optimal_edit_bounds('aaa','')['delete'],[3,3])
        self.assertEqual(optimal_edit_bounds('','xy')['insert'],[2,2])
    def test_partial_character_improvement_does_not_increase_word_correctness(self):
        a={'x':dict(length=5,edits=1,correct=False)};b={'x':dict(length=5,edits=3,correct=False)}
        r=summarize_group('both_wrong',['x'],a,b);self.assertEqual(r['edit_reduction'],2);self.assertEqual(r['word_net_correct'],0)

if __name__=='__main__':unittest.main()
