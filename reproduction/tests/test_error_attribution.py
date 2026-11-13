import unittest
from itertools import product

from reproduction.analysis.error_attribution import edit_detail, delta_rows


class AttributionTests(unittest.TestCase):
    def test_ambiguous_alignment_keeps_deletion_range(self):
        result=edit_detail('ab','ba')
        self.assertEqual((result['deletion_min'],result['deletion_max']),(0,1))
        self.assertEqual(edit_detail('book','bok')['deletions'],1)
        self.assertEqual(edit_detail('','ab')['insertions'],2)

    def test_deletion_bounds_against_exhaustive_paths(self):
        def paths(a,b):
            if not a:return [(len(b),0)]
            if not b:return [(len(a),len(a))]
            return ([(c+(a[0]!=b[0]),d) for c,d in paths(a[1:],b[1:])]+
                    [(c+1,d+1) for c,d in paths(a[1:],b)]+
                    [(c+1,d) for c,d in paths(a,b[1:])])
        strings=['']+[''.join(p) for n in [1,2,3] for p in product('ab',repeat=n)]
        for a in strings:
            for b in strings:
                variants=paths(a,b);cost=min(c for c,d in variants)
                counts=[d for c,d in variants if c==cost]
                result=edit_detail(a,b)
                self.assertEqual((result['deletion_min'],result['deletion_max']),(min(counts),max(counts)))

    def test_inverse_length_reweights_equal_probability_transcripts(self):
        probability=[.5,.5];length=[1,2]
        weight=[p/n for p,n in zip(probability,length)]
        q=[w/sum(weight) for w in weight]
        self.assertAlmostEqual(q[0],2/3)
        self.assertAlmostEqual(q[1],1/3)

    def test_paired_edit_changes_and_symbol_only_labels(self):
        def row(pred,gt='abc'):
            return dict(ground_truth=gt,gt_length=len(gt),pred_length=len(pred),correct=pred==gt,
                        edits=sum(edit_detail(gt,pred)[k] for k in ['deletions','insertions','substitutions']),
                        length_ratio=len(pred)/len(gt) if gt else None,**edit_detail(gt,pred))
        values=delta_rows({'a':row('ab')},{'a':row('acc')})
        self.assertEqual(values['deletions_increase'],1)
        self.assertEqual(values['substitutions_increase'],-1)
        self.assertEqual(values['predicted_characters_delta'],-1)
        self.assertEqual(values['cer_improvement_pp'],0)
        empty=delta_rows({'a':row('','')},{'a':row('','')})
        self.assertIsNone(empty['length_ratio_delta'])
        self.assertIsNone(empty['cer_improvement_pp'])


if __name__=='__main__':unittest.main()
