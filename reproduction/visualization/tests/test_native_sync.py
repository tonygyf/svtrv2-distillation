import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch,Mock
from reproduction.visualization.research_dashboard import native_sync as sync

class NativeSyncChecks(unittest.TestCase):
    def test_adaptive_quality_is_discovered_in_current_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'reproduction/runs/textzoom-explore70/AQ-Rank-seed42';folder.mkdir(parents=True)
            for name,data in [('config.json',{'method':'AQ-Rank','seed':42}),('completed.json',{'global_step':3900,'smoke':False})]:
                (folder/name).write_text(json.dumps(data))
            (folder/'events.jsonl').write_text('{}\n')
            with patch.object(sync,'ROOT',root),patch.object(sync,'CURRENT_ONLY',True):items=sync.discover()
            self.assertEqual(len(items),1);self.assertEqual(items[0]['code'],'AQ-Rank')
            self.assertIn('训练难度自适应',items[0]['name'])
    def test_endpoint_controls_are_registered_in_current_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'reproduction/runs/textzoom-endpoint/End-HMH-seed42';folder.mkdir(parents=True)
            (folder/'config.json').write_text(json.dumps({'method':'End-HMH','seed':42}))
            (folder/'completed.json').write_text(json.dumps({'global_step':3900,'smoke':False}))
            (folder/'events.jsonl').write_text('{}\n')
            with patch.object(sync,'ROOT',root),patch.object(sync,'CURRENT_ONLY',True):items=sync.discover()
            self.assertEqual(len(items),1);self.assertEqual(items[0]['code'],'End-HMH')
            self.assertIn('HR→MR→HR',items[0]['name'])
    def test_discovery_excludes_smoke_and_diagnostics_and_is_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def make(relative,smoke=False):
                p=root/'reproduction/runs'/relative;p.mkdir(parents=True)
                (p/'config.json').write_text(json.dumps({'method':'E1-SW','seed':42}))
                (p/'completed.json').write_text(json.dumps({'global_step':3900,'smoke':smoke}))
                (p/'events.jsonl').write_text('{}\n')
            make('textzoom-schedules/E1-SW-seed42');make('textzoom-schedules/smoke',True);make('textzoom-schedules/diagnostics/real-model-check')
            with patch.object(sync,'ROOT',root):
                a=sync.discover();b=sync.discover()
            self.assertEqual(len(a),1);self.assertEqual(a[0]['signature'],b[0]['signature']);self.assertIn('E1-SW',a[0]['name'])
    def test_native_history_preserves_steps_without_one_point_final_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            events=[{'event':'train','step':10,'epoch':1,'loss':2.,'kd_loss':0.}, {'event':'train','step':20,'epoch':1,'loss':1.}, {'event':'validation','step':20,'epoch':1,'metrics':{'accuracy':.7}}, {'event':'validation','step':30,'epoch':2,'metrics':{'accuracy':.8,'cer':.2}}]
            (folder/'events.jsonl').write_text('\n'.join(json.dumps(x) for x in events)+'\n')
            item={'folder':folder,'name':'test','code':'E1','seed':42,'run_id':'12345678','config':{},'completion':{},'source_sha256':{}}
            run=Mock()
            with patch.object(sync.swanlab,'init',return_value=run) as init:
                result=sync.import_one(item)
            self.assertEqual(result['history_points'],3);self.assertEqual([c.kwargs['step'] for c in run.log.call_args_list],[10,20,30])
            self.assertEqual(run.log.call_args_list[1].args[0]['TextZoom/开发/词准确率_percent'],70.)
            self.assertNotIn('TextZoom/开发/CER_percent',run.log.call_args_list[1].args[0])
            self.assertEqual(run.log.call_args_list[2].args[0]['TextZoom/开发/CER_percent'],20.)
            self.assertEqual(init.call_args.kwargs['config']['best_validation_epoch'],2)
            self.assertFalse(any('final' in k.lower() for call in run.log.call_args_list for k in call.args[0]))
            run.finish.assert_called_once()
if __name__=='__main__':unittest.main()
