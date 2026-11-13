"""Read-only fixed-model inference, exact train-only calibration, resumable output."""
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from reproduction.common import ROOT, ctc_model
from reproduction.textzoom.data import image
from reproduction.textzoom.aligned.components import OfficialPairs
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.analysis.blank_audit.registry import OUT, guard
from reproduction.analysis.blank_audit.core import transcript, fit_offset, score, metrics


def name(model): return f'{model["code"]}-seed{model["seed"]}'


def batches(records, dataset):
    resizer = OfficialPairs('dev', augment=False).resizer
    pending = []
    for row in records:
        if dataset == 'estr':
            with Image.open(ROOT / row['image_path']) as im: im = im.convert('RGB')
        else: im = image(row['split'], row['index'], 'lr')
        ratio = max(1, min(12, round(im.width / im.height)))
        value = resizer.resize_norm_img({'image': im}, ratio, padding=False)
        assert value is not None, row['sample_id']
        pending.append((row, value['image']))
    groups = []
    logical = [pending] if dataset == 'estr' else [pending[i:i+128] for i in range(0, len(pending), 128)]
    for batch in logical:
        shaped = {}
        for r, tensor in batch: shaped.setdefault(tuple(tensor.shape), []).append((r, tensor))
        for shape in sorted(shaped):
            group = shaped[shape]
            for start in range(0, len(group), 32 if dataset == 'estr' else 128):
                chunk = group[start:start+ (32 if dataset == 'estr' else 128)]
                groups.append(([r for r, _ in chunk], torch.stack([v for _, v in chunk])))
    return groups


def write_predictions(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(''.join(json.dumps(r, ensure_ascii=False, allow_nan=False) + '\n' for r in rows))
    temp.replace(path)


def load_cache(path):
    with np.load(path, allow_pickle=False) as data:
        offsets = data['offsets']; ids = data['ids']; gt = data['gt']; chars = data['characters'].tolist()
        rows = [dict(sample_id=str(ids[i]), ground_truth=str(gt[i]),
                     nonblank=data['nonblank'][offsets[i]:offsets[i+1]].copy(),
                     margin=data['margin'][offsets[i]:offsets[i+1]].copy(),
                     odds=data['odds'][offsets[i]:offsets[i+1]].copy()) for i in range(len(ids))]
    return rows, chars


@torch.inference_mode()
def infer(model_info, groups, dataset, cache=False):
    key = name(model_info); target = OUT / 'cache' / f'{dataset}-{key}.npz'
    if cache and target.exists(): return load_cache(target)
    assert sha(ROOT / model_info['checkpoint']) == model_info['checkpoint_sha256']
    model, _, decoder = ctc_model('tiny', ROOT / model_info['checkpoint'])
    model = model.cuda().eval().requires_grad_(False)
    assert all(not p.requires_grad for p in model.parameters()) and not model.training
    captured = {}
    handle = model.decoder.fc.register_forward_hook(lambda m, i, o: captured.update(logits=o))
    result = []
    for records, x in groups:
        output = model(x.cuda()); raw = captured.pop('logits').float()
        assert torch.isfinite(raw).all() and torch.equal(raw.argmax(-1), output.argmax(-1))
        nonblank, ids = raw[..., 1:].max(-1); ids += 1
        margins = (raw[..., 0].double() - nonblank.double()).cpu().numpy()
        odds = (raw[..., 0] - raw[..., 1:].logsumexp(-1)).cpu().numpy()
        ids = ids.cpu().numpy().astype(np.int16)
        original = output.argmax(-1).cpu().numpy()
        assert np.array_equal(np.where(margins >= 0, 0, ids), original)
        for i, r in enumerate(records):
            c = dict(sample_id=r['sample_id'], ground_truth=r['ground_truth'],
                     nonblank=ids[i], margin=margins[i], odds=odds[i])
            result.append(c)
    handle.remove(); del model; gc.collect(); torch.cuda.empty_cache()
    result.sort(key=lambda r: r['sample_id'])
    assert len(result) == len({r['sample_id'] for r in result}) == sum(len(r) for r, x in groups)
    if cache:
        target.parent.mkdir(parents=True, exist_ok=True)
        offsets = np.cumsum([0] + [len(r['margin']) for r in result])
        temp = target.with_suffix('.tmp')
        with temp.open('wb') as stream:
            np.savez_compressed(stream, offsets=offsets, ids=[r['sample_id'] for r in result],
                gt=[r['ground_truth'] for r in result], characters=decoder.character,
                **{k: np.concatenate([r[k] for r in result]) for k in ['nonblank', 'margin', 'odds']})
        temp.replace(target)
    return result, decoder.character


def decode(cases, chars, b):
    return [score(r['sample_id'], r['ground_truth'], transcript(r['nonblank'], r['margin'], b, chars)) for r in cases]


def historical_check(info, rows, dataset):
    if dataset == 'dev':
        p = (ROOT / info['checkpoint']).parent / 'last-dev-predictions.jsonl'
    else:
        code = info['code']; parent = 'base-curriculum-20261113' if code.startswith('KD-') else 'fixed-20261113'
        p = ROOT / f'reproduction/results/estr/{parent}/{name(info)}-predictions.jsonl'
    if not p.exists(): return False
    old = {r['sample_id']: r for r in map(json.loads, p.read_text().splitlines())}
    assert set(old) == {r['sample_id'] for r in rows}, (info, dataset)
    assert all(r['prediction'] == old[r['sample_id']]['prediction'] and
               r['ground_truth'] == old[r['sample_id']]['ground_truth'] for r in rows), (info, dataset, 'historical prediction mismatch')
    return True


def progress(task, completed, total, current=None, status='running', error=None):
    save(OUT / f'progress-{task}.json', dict(status=status, completed=completed, total=total,
         current=current, error=error, updated=time.time(), no_training=True))


def task_a(protocol, manifest):
    models = protocol['task_a']; groups = batches(manifest['test'], 'test')
    for i, info in enumerate(models):
        key = name(info); progress('a', i, len(models), key)
        target = OUT / 'test' / f'{key}.json'
        if target.exists():
            assert read(target)['checkpoint_sha256'] == info['checkpoint_sha256']; continue
        cases, chars = infer(info, groups, 'test')
        rows = decode(cases, chars, 0)
        write_predictions(OUT / 'test' / f'{key}-predictions.jsonl', rows)
        save(target, dict(**info, metrics=metrics(rows), by_difficulty={d: metrics([r for r in rows if r['sample_id'].startswith('test/' + d + '/')]) for d in ['easy', 'medium', 'hard']}))
        print(json.dumps(dict(task='a', model=key, **metrics(rows))), flush=True)
    progress('a', len(models), len(models), status='complete')


def task_b(protocol, manifest):
    models = protocol['controls'] + protocol['task_b']
    groups = {d: batches(manifest[d], d) for d in ['train1024', 'dev', 'estr']}
    # Freeze every train-only b before observing any new Dev/ESTR scores.
    for i, info in enumerate(models):
        key = name(info); progress('b', i, len(models), 'train calibration: ' + key)
        cases, chars = infer(info, groups['train1024'], 'train1024', cache=True)
        raw = decode(cases, chars, 0); train = metrics(raw)
        target = OUT / 'calibration' / f'{key}.json'
        if 'control' not in info:
            record = dict(**info, b=0., train=train, kind='unmodified no-KD reference')
        else:
            control = read(OUT / 'calibration' / f'{info["control"]}-seed{info["seed"]}.json')
            assert train['characters'] == control['train']['characters']
            fit = fit_offset(cases, chars, control['train']['predicted_characters'])
            record = dict(**info, **fit, train=train, target_length_ratio=control['train']['length_ratio'],
                          calibration_samples=1024, manifest_sha256=protocol['data_manifest_sha256'])
        if target.exists(): assert read(target) == record
        else: save(target, record)
    save(OUT / 'calibration' / 'completed.json', dict(status='complete', models=len(models),
         frozen_before_new_evaluation=True, completed_at=time.time(), no_dev_or_estr_fitting=True))
    for i, info in enumerate(models):
        key = name(info); progress('b', i, len(models), 'Dev/ESTR: ' + key)
        calibration = read(OUT / 'calibration' / f'{key}.json'); b = calibration['b']
        for dataset in ['dev', 'estr']:
            target = OUT / dataset / f'{key}.json'
            if target.exists():
                assert read(target)['b'] == b and read(target)['checkpoint_sha256'] == info['checkpoint_sha256']; continue
            cases, chars = infer(info, groups[dataset], dataset, cache=True)
            raw = decode(cases, chars, 0); historical = historical_check(info, raw, dataset)
            calibrated = decode(cases, chars, b)
            for label, rows in [('raw', raw), ('calibrated', calibrated)]:
                write_predictions(OUT / dataset / f'{key}-{label}-predictions.jsonl', rows)
            # mean over per-image frame averages, not a length-weighted frame pool.
            blank = {}
            for label, offset in [('raw', 0.), ('calibrated', b)]:
                blank[label] = float(np.mean([np.mean(1 / (1 + np.exp(-np.clip(r['odds'].astype(float) - offset, -700, 700)))) for r in cases]))
            save(target, dict(**info, b=b, raw=metrics(raw), calibrated=metrics(calibrated),
                 blank_mean=blank, historical_raw_predictions_exact=historical))
            print(json.dumps(dict(task='b', dataset=dataset, model=key, b=b,
                                 raw=metrics(raw), calibrated=metrics(calibrated))), flush=True)
    progress('b', len(models), len(models), status='complete')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--task', choices=['a', 'b'], required=True)
    task = parser.parse_args().task
    torch.set_num_threads(2); torch.backends.cudnn.benchmark = False
    protocol = guard(); manifest = read(OUT / 'sample-manifest.json')
    try:
        (task_a if task == 'a' else task_b)(protocol, manifest); guard()
    except Exception as error:
        previous = read(OUT / f'progress-{task}.json') if (OUT / f'progress-{task}.json').exists() else {}
        progress(task, previous.get('completed', 0), previous.get('total', 0), previous.get('current'), 'failed', str(error)); raise


if __name__ == '__main__': main()
