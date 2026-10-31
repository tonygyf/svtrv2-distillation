"""CPU-only checks for recovery scheduling and full-result acceptance."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reproduction.scripts import recover_suite as recovery
from reproduction.scripts import drain_to_one_gpu as drain


class RecoveryTests(unittest.TestCase):
    def test_drain_validates_checkpoint_before_stopping_only_that_method(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(drain, 'ROOT', Path(directory)):
            folder = Path(directory) / 'reproduction/runs/full/kd/stage2'
            folder.mkdir(parents=True)
            (folder / 'latest.pth').write_bytes(b'checkpoint')
            (folder / 'console.log').write_text(
                'save ckpt to /workspace/reproduction/runs/full/kd/stage2/latest.pth\n')
            with patch.object(drain, 'run', return_value='{"epoch": 1, "global_step": 3150}') as verify, \
                    patch.object(drain.subprocess, 'run') as stop:
                drain.finish_epoch_and_stop('kd')
            self.assertIn('weights_only=False', verify.call_args.args[0][-1])
            self.assertEqual(stop.call_args.args[0][-1],
                             '^python -m reproduction.train --method kd --stage 2 ')
            self.assertTrue(stop.call_args.kwargs['check'])

    def test_existing_training_and_evaluation_are_reserved(self):
        output = '\n'.join([
            'PID STAT COMMAND',
            '10 Sl python -m reproduction.train --method kd --stage 1',
            '11 Z python -m reproduction.train --method skd --stage 1',
            '12 Sl python -m reproduction.evaluate --checkpoint /workspace/reproduction/runs/full/rld/stage2/latest.pth',
            '13 S sleep infinity',
        ])
        with patch.object(recovery, 'command', return_value=output):
            self.assertEqual(recovery.active_methods(['container']), {'kd', 'rld'})

    def test_occupancy_requires_valid_process_evidence(self):
        self.assertEqual(recovery.occupied_uuids(''), set())
        self.assertEqual(recovery.occupied_uuids('GPU-a, 123\nGPU-a, 456'), {'GPU-a'})
        for invalid in ['GPU-a, N/A', 'unavailable', 'GPU-a, 123, extra']:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                recovery.occupied_uuids(invalid)

    def test_completion_requires_every_dataset_condition_and_full_budget(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(recovery, 'ROOT', Path(directory)):
            root = Path(directory)
            results = root / 'reproduction/results'
            results.mkdir(parents=True)
            datasets = [f'evaluation/dataset{i}' for i in range(15)]
            manifest = {'files': [{'path': f'{dataset}/data.mdb'} for dataset in datasets]}
            (results / 'data-manifest.json').write_text(json.dumps(manifest))
            rows = [{'dataset': dataset, 'condition': condition, 'partial': False,
                     'samples': 10, 'dataset_samples': 10}
                    for dataset in datasets for condition in ['clean', 'dark', 'noise', 'blur']]
            for stage in [1, 2]:
                folder = root / f'reproduction/runs/full/kd/stage{stage}'
                folder.mkdir(parents=True)
                (folder / 'completed.json').write_text(json.dumps({
                    'method': 'kd', 'stage': stage, 'epochs': 20, 'seed': 42,
                    'data_ratio': 1, 'smoke': False}))
            report = results / 'full-kd.json'
            self.assertFalse(recovery.full_report_complete('kd'))
            report.write_text(json.dumps({'rows': rows}))
            self.assertTrue(recovery.full_report_complete('kd'))
            for field, value in [('partial', True), ('samples', 9), ('dataset', 'evaluation/unknown')]:
                modified = [dict(row) for row in rows]
                modified[0][field] = value
                report.write_text(json.dumps({'rows': modified}))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    recovery.full_report_complete('kd')
            report.write_text(json.dumps({'rows': rows[1:]}))
            with self.assertRaises(ValueError):
                recovery.full_report_complete('kd')
            report.write_text(json.dumps({'rows': rows}))
            completion = root / 'reproduction/runs/full/kd/stage2/completed.json'
            payload = json.loads(completion.read_text())
            for field, value in [('epochs', 1), ('seed', 0), ('data_ratio', .01),
                                 ('smoke', True), ('method', 'rld'), ('stage', 1)]:
                completion.write_text(json.dumps(dict(payload, **{field: value})))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    recovery.full_report_complete('kd')


if __name__ == '__main__':
    unittest.main()
