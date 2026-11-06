import unittest
from reproduction.textzoom.analyze_attribution import error_comparison

def row(gt,pred,edits):
    from rapidfuzz.distance import Levenshtein
    from collections import Counter
    counts=Counter(x.tag for x in Levenshtein.editops(gt,pred))
    return dict(gt=gt,pred=pred,edits=edits,correct=gt==pred,replace=counts['replace'],insert=counts['insert'],delete=counts['delete'])

class ErrorAttributionTests(unittest.TestCase):
    def test_word_gain_can_coexist_with_more_character_errors(self):
        baseline={'a':row('cat','car',1),'b':row('dog','dog',0),'c':row('hello','hella',1)}
        candidate={'a':row('cat','cat',0),'b':row('dog','dog',0),'c':row('hello','xxxxx',5)}
        result,cases=error_comparison(candidate,baseline,42)
        self.assertEqual(result['word_groups']['new_correct']['images'],1)
        self.assertEqual(result['word_groups']['both_wrong']['edits_saved'],-4)
        self.assertEqual(sum(r['edits_saved'] for r in result['word_groups'].values()),-3)
        self.assertEqual(sum(result['edit_operation_reductions'].values()),-3)
        self.assertEqual(len(cases),2)

    def test_empty_normalized_label_counts_insertions(self):
        result,_=error_comparison({'x':row('','a',1)},{'x':row('','',0)},43)
        self.assertEqual(result['word_groups']['lost_correct']['images'],1)
        self.assertEqual(result['edit_operation_reductions']['insert'],-1)

if __name__=='__main__':unittest.main()
