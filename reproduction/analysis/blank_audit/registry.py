"""Freeze checkpoint/data inventory before inference; no historical mutation."""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from reproduction.common import ROOT
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.data import Pairs
from reproduction.textzoom.drop_path.analyze import folder as factorial_folder
from reproduction.textzoom.base_curriculum.analyze import folder as kd_folder

OUT = ROOT / 'reproduction/results/blank-audit-20261113'
SEEDS = [42, 43, 44, 123, 2024]
CALIBRATION_SEED = 20261113


def item(code, seed, path, **extra):
    done = read(path / 'completed.json')
    assert done['epochs'] == 30 and done['global_step'] == 3900
    return dict(code=code, seed=seed, checkpoint=str((path / 'last.pth').relative_to(ROOT)),
                checkpoint_sha256=sha(path / 'last.pth'), **extra)


def sample_records(partition):
    return [dict(sample_id=f'{split}/{r["index"]:09d}', split=split, index=r['index'],
                 ground_truth=r['word'], pair_hashes=r['pair_hashes'])
            for split, r in Pairs(partition).items]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'protocol.json'
    if target.exists(): return read(target)
    factorial = []
    for mode in ['default', 'zero']:
        for branch in ['e1', 'dual']:
            for seed in SEEDS:
                code = f'DP{mode.title()}-' + ('E1' if branch == 'e1' else 'DualLR')
                factorial.append(item(code, seed, factorial_folder(branch, mode, seed), mode=mode, branch=branch))
    consistency = [item('Consistency-DualLR', seed,
                   ROOT / f'reproduction/runs/textzoom-drop-path/Consistency-DualLR-seed{seed}',
                   control='Domain-L') for seed in SEEDS[:3]]
    candidates = []
    for code, control in [('KD-Reverse-Base', 'Order-Reverse'), ('KD-Reverse-Tiny', 'Order-Reverse'),
                          ('KD-HMH-Base', 'End-HMH'), ('KD-S1-Base', 'StageAux-S1')]:
        for seed in SEEDS[:3]: candidates.append(item(code, seed, kd_folder(code, seed), control=control))
    candidates += consistency
    controls = [item(code, seed, kd_folder(code, seed)) for code in
                ['Order-Reverse', 'End-HMH', 'StageAux-S1', 'Domain-L'] for seed in SEEDS[:3]]
    train, dev = sample_records('train'), sample_records('dev')
    test = sum([sample_records('test/' + difficulty) for difficulty in ['easy', 'medium', 'hard']], [])
    assert (len(train), len(dev), len(test)) == (16522, 837, 4373)
    indices = sorted(np.random.default_rng(CALIBRATION_SEED).choice(len(train), 1024, replace=False).tolist())
    subset = [train[i] for i in indices]
    assert len({r['sample_id'] for r in subset}) == 1024
    train_hashes = {h for r in train for h in r['pair_hashes']}
    test_hashes = {h for r in test for h in r['pair_hashes']}
    assert not train_hashes.intersection(test_hashes)
    estr_protocol = ROOT / 'reproduction/results/estr/fixed-20261113/protocol.json'
    estr = read(estr_protocol)['images']; assert len(estr) == 60
    for row in estr: assert sha(ROOT / row['image_path']) == row['sha256']
    dataset = dict(train1024=subset, dev=dev, test=test, estr=estr)
    save(OUT / 'sample-manifest.json', dataset)
    source_paths = list(Path(__file__).parent.glob('*.py')) + [ROOT / p for p in
        ['reproduction/common.py', 'reproduction/textzoom/data.py', 'reproduction/textzoom/aligned/components.py',
         'reproduction/textzoom/evaluate.py', 'reproduction/textzoom/paired_comparison.py',
         'openrec/modeling/decoders/rctc_decoder.py', 'tools/data/ratio_dataset_tvresize.py',
         'weights/tiny/config.yml']]
    protected = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    for model in factorial + candidates + controls:
        path = ROOT / model['checkpoint']
        for name in ['last.pth', 'config.json', 'events.jsonl', 'completed.json', 'last-dev-predictions.jsonl']:
            p = path.parent / name
            if p.exists(): protected[str(p.relative_to(ROOT))] = sha(p)
    for p in [ROOT / 'reproduction/results/textzoom/data-audit.json', estr_protocol]:
        protected[str(p.relative_to(ROOT))] = sha(p)
    protocol = dict(registered_at=time.time(), no_training=True, selection='All pre-fixed epoch30 Last, no model selection',
        task_a=factorial + consistency, task_b=candidates, controls=controls,
        data_manifest_sha256=sha(OUT / 'sample-manifest.json'), protected=protected,
        sample_seed=CALIBRATION_SEED, calibration_samples=1024, blank_index=0,
        inference='Frozen FP32 model, native official MSR from LR ratio; no augmentation, padding, lexicon, TTA or new training; raw decoder FC logits captured before softmax.',
        calibration=dict(range=[0., 10.], objective='Absolute pooled normalized predicted character count difference vs paired no-KD control on the same train1024.',
            search='Exact enumeration of all greedy-path breakpoint intervals in [0,10]; b=0 and nextafter(threshold,+inf), float64 margins; ties retain blank; equal objective prefers smaller b.',
            unreachable='Report closest attainable value, gap and reachability; never extend range or tune using Dev/ESTR.',
            transfer='Each candidate uses its one train-only b unchanged on Dev and ESTR; no-KD remains b=0.'),
        task_a_comparisons=['default DualLR vs E1', 'zero DualLR vs E1', 'default improvement minus zero improvement (interaction)', 'Consistency vs default DualLR seeds42/43/44 (secondary)'],
        task_a_pass='Default CER improvement >=0.15pp with paired-image95% CI excluding0; zero-column CER95% CI includes0. Report interaction separately; no further training.',
        bootstrap=dict(resamples=10000, seed=20261105, primary='Paired-image resampling after averaging same-image seed errors; pooled CER denominator; also report crossed-seed/image and paired seed signs.', strata='overall and easy/medium/hard; no multiplicity adjustment'),
        task_b_interpretation='Deletion reduction and CER>=0.15pp improvement vs noKD are descriptive support for this decoding intervention; no automatic training or causal root-mechanism claim.',
        history_limits=['Test4373 previously score-exposed, unified review not blind confirmation.', 'Dev837 reused for extensive exploration; ESTR60 already exposed and source/pretraining overlap unresolved.', 'No scene IDs; image bootstrap ignores scene dependence. Seeds3/5 are small; no general CTC law from15 related runs.'],
        gpu_policy='At most two previously authorized idle GPUs; separate inference workers A/B under existing exclusive suite lock.')
    save(target, protocol)
    return protocol


def guard():
    protocol = read(OUT / 'protocol.json')
    assert sha(OUT / 'sample-manifest.json') == protocol['data_manifest_sha256']
    for name, digest in protocol['protected'].items(): assert sha(ROOT / name) == digest, name
    return protocol


if __name__ == '__main__':
    p = prepare(); guard(); print(json.dumps(dict(test_checkpoints=len(p['task_a']), calibration_models=len(p['task_b']), controls=len(p['controls']))))
