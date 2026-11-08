import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np,torch
from reproduction.textzoom.comprehensive_audit import curve_summary
from reproduction.textzoom.audit_integrity import msr_digest
from reproduction.textzoom import comprehensive_audit as audit

class CurveAuditTests(unittest.TestCase):
    def test_normalized_empty_gt_is_reported_without_changing_primary_metric(self):
        cases={('example',42,'last'):{'a':dict(length=0,correct=True,prediction='$',ground_truth='&'),'b':dict(length=3,correct=True,prediction='CAT',ground_truth='CAT')}}
        with tempfile.TemporaryDirectory() as d,patch.object(audit,'OUT',Path(d)):r=audit.normalization_sensitivity(cases)['rows'][0]
        self.assertEqual(r['normalized_accuracy'],100);self.assertEqual(r['nonempty_gt_accuracy'],100);self.assertEqual(r['strict_raw_accuracy'],50);self.assertEqual(r['empty_gt_samples'],1)
    def test_msr_hash_accepts_official_tensor_and_retains_shape(self):
        value=np.arange(24,dtype=np.float32).reshape(3,2,4)
        self.assertEqual(msr_digest(value),msr_digest(torch.from_numpy(value)))
        self.assertNotEqual(msr_digest(value),msr_digest(value.reshape(3,4,2)))
    def curves(self,cer):
        val=[dict(metrics=dict(cer=c,accuracy=.72 if i==9 else .70)) for i,c in enumerate(cer)]
        ep=[dict(ctc_loss=1/(i+1),sgm_loss=1/(i+1),supervised_loss=2/(i+1)) for i in range(30)]
        return val,ep
    def test_best_last_gap_alone_is_not_late_overfitting(self):
        r=curve_summary(*self.curves([.2]*30))
        self.assertEqual(r['best_word_epoch'],10);self.assertEqual(r['min_cer_epoch'],1)
        self.assertGreater(r['best_word_minus_last_pp'],0);self.assertFalse(r['opposing_late_trends'])
    def test_late_opposing_trends_are_measured_without_claiming_causality(self):
        r=curve_summary(*self.curves([.2]*20+[.2+.001*i for i in range(10)]))
        self.assertTrue(r['opposing_late_trends']);self.assertAlmostEqual(r['late_cer_change_pp'],.5)
        self.assertEqual(r['late_cer_above_previous5'],5)
    def test_stage_and_final_epoch_are_not_pooled(self):
        r=curve_summary(*self.curves([.3]*10+[.2]*10+[.1]*10))
        self.assertAlmostEqual(r['epochs']['10']['cer'],30);self.assertAlmostEqual(r['epochs']['20']['cer'],20)
        self.assertAlmostEqual(r['epochs']['30']['cer'],10);self.assertFalse(r['opposing_late_trends'])
if __name__=='__main__':unittest.main()
