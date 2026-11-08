import json
from pathlib import Path
import tempfile
import unittest
from research_dashboard.registry import parse_report
from research_dashboard.charts import specs
from research_dashboard import service
class DashboardChecks(unittest.TestCase):
    def test_endpoint_controls_keep_single_and_three_seed_scopes(self):
        data=service.endpoint_data()
        self.assertEqual(len(data['progress']['jobs']),5)
        self.assertTrue(all(r['seed']==42 for r in data['rows'] if r['code'].startswith('End-')))
        self.assertFalse(service.endpoint_errors(candidate='End-HMH',seed=43)['available'])
        with self.assertRaises(Exception):service.endpoint_folder('../outside',42)
    def test_order_repeat_does_not_fabricate_double_lr_seeds(self):
        data=service.order_repeat_data()
        rows=[r for r in data['rows'] if r['code']=='Domain-L']
        self.assertEqual({r['seed'] for r in rows},{42})
        self.assertFalse(service.order_repeat_errors(control='Domain-L',seed=43)['available'])
        with self.assertRaises(Exception):service.order_repeat_folder('../outside',42)
    def test_incomplete_predictions_are_not_reported_as_final_last(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);(folder/'last-dev-predictions.jsonl').write_text('{}\n')
            self.assertFalse(service.paired_error_data(folder,folder,'last','all',0,20)['available'])
    def test_routes_do_not_shadow_archived_teacher_transfer(self):
        paths=[r.path for r in service.app.routes]
        self.assertEqual(len(paths),len(set(paths)))
        self.assertIn('/api/transfer',paths)
        self.assertIn('/api/progressive-transfer',paths)
        self.assertIn('/api/attribution',paths)
    def test_report_keeps_best_last_and_excludes_partial_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'project';root.mkdir();path=root/'E1-last.json'
            path.write_text(json.dumps({'experiment':'LR微调','checkpoint_kind':'last','input_protocol':'fixed','rows':[{'dataset':'TextZoom/easy','condition':'lr','accuracy':.8,'cer':.1,'samples':10,'dataset_samples':10,'partial':False},{'dataset':'TextZoom/hard','condition':'lr','accuracy':.9,'samples':5,'dataset_samples':10}]}))
            rows=parse_report(path,root);self.assertEqual(len(rows),1);self.assertEqual(rows[0]['checkpoint_kind'],'last');self.assertEqual(rows[0]['accuracy'],80);self.assertEqual(rows[0]['cer'],10)
    def test_weighted_textzoom_aggregate_and_no_dataset_guessing(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'result.json';p.write_text(json.dumps({'rows':[{'dataset':'TextZoom/'+name,'condition':'lr','accuracy':correct/n,'samples':n,'correct':correct,'characters':n,'character_errors':n-correct} for name,n,correct in [('easy',10,8),('medium',20,10),('hard',30,6)]]}))
            rows=parse_report(p,root);aggregate=next(x for x in rows if '全部' in x['dataset']);self.assertEqual(aggregate['accuracy'],40);self.assertEqual(aggregate['samples'],60)
            p.write_text(json.dumps({'accuracy':.8}));self.assertEqual(parse_report(p,root),[])
    def test_final_charts_are_bars_for_single_point(self):
        options=specs([{'model':'Student','checkpoint_kind':'last','accuracy':80.,'cer':4.}])
        for chart in options.values():self.assertEqual(chart['series'][0]['type'],'bar')
    def test_comparison_cannot_mix_protocol_or_dataset(self):
        old=service.registry.catalog
        try:
            service.registry.catalog={'rows':[{'project':'p','dataset':'d','condition':'lr','protocol':'fixed','checkpoint_kind':'last'},{'project':'p','dataset':'other','condition':'lr','protocol':'fixed','checkpoint_kind':'last'},{'project':'p','dataset':'d','condition':'lr','protocol':'MSR','checkpoint_kind':'last'}]}
            self.assertEqual(len(service.select('p','d','lr','fixed')),1)
            with self.assertRaises(Exception):service.select('p','','lr','fixed')
        finally:service.registry.catalog=old

class ProcessFormatChecks(unittest.TestCase):
    def test_non_english_predictions_keep_characters(self):
        self.assertEqual(service.normalize_prediction({'normalization':'raw'},'暗光文字'),'暗光文字')
        self.assertEqual(service.normalize_prediction({'normalization':'lower_alnum'},'A-b!'),'ab')
    def test_mmcv_json_lines_are_curves_not_final_metrics(self):
        from research_dashboard.registry import Registry
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'training.log.json'
            p.write_text('\n'.join(json.dumps(x) for x in [{'env_info':'metadata','seed':42},{'mode':'train','iter':1,'epoch':1,'loss':3.},{'mode':'train','iter':2,'epoch':1,'loss':2.}]))
            r=Registry();r.catalog={'curves':[{'id':'mmcv','name':'训练','source':str(p)}]}
            curve=r.curve('mmcv');self.assertEqual(curve['series']['训练/总损失'],[[1,3.],[2,2.]])
            self.assertEqual(curve['x_label'],'源 iter')


class FocusAndProofChecks(unittest.TestCase):
    def test_focus_uses_matched_seeds_and_never_picks_test_best(self):
        from research_dashboard.focused import study_data
        rows=[]
        for seed,value in [(42,70.),(43,72.),(44,74.)]:
            rows.append({'source':f'/p/E1-seed{seed}-last.json','project':'svtrv2-distillation','dataset':'TextZoom/easy','condition':'lr','protocol':'RGB bicubic 32x128 [-1,1]; norm=lower_alnum','checkpoint_kind':'last','seed':seed,'accuracy':value,'cer':10.,'samples':1619,'checkpoint':'model.pth'})
        rows.append(dict(rows[0],checkpoint_kind='best',accuracy=99.))
        rows.append(dict(rows[0],protocol='different',accuracy=100.))
        data=study_data({'rows':rows,'generated_at':'now'},'TextZoom/easy')
        e1=next(r for r in data['main'] if r['family']=='E1')
        self.assertEqual(e1['accuracy'],72.);self.assertEqual(e1['accuracy_std'],2.);self.assertEqual(e1['n_seeds'],3)
        self.assertIsNone(next(r for r in data['main'] if r['family']=='E3')['accuracy'])
    def test_proof_selection_is_frozen_and_rejects_path_traversal(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);snapshot=root/'saved';snapshot.mkdir()
            row={'project':'p','dataset':'d','condition':'lr','protocol':'fixed','checkpoint_kind':'last','accuracy':70.}
            (snapshot/'catalog.json').write_text(json.dumps({'rows':[row]}))
            with patch.object(service,'PROOFS',root):
                self.assertEqual(service.select('p','d','lr','fixed',proof='saved')[0]['accuracy'],70.)
                with self.assertRaises(Exception):service.catalog_for('../outside')

if __name__=='__main__':unittest.main()
