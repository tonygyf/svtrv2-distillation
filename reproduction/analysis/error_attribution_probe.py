"""Read-only fixed-checkpoint posterior probes; never trains or selects models."""
import fcntl
import gzip
import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from reproduction.common import ROOT, ctc_model
from reproduction.textzoom.aligned.components import OfficialPairs, collate
from reproduction.textzoom.base_curriculum.analyze import folder
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.order_controls.run import GPUS, gpu_state
from reproduction.textzoom.reliability import sequence_confidence
from reproduction.textzoom.train import encode

OUT = ROOT / 'reproduction/results/error-attribution-20261113'
DEV = ROOT / 'reproduction/results/textzoom/base-curriculum'
ESTR = ROOT / 'reproduction/results/estr/base-curriculum-20261113'
SEEDS = [42, 43, 44]


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    dev, estr = read(DEV / 'comparison.json'), read(ESTR / 'comparison.json')
    jobs, files = [], {Path(__file__), DEV / 'comparison.json', ESTR / 'comparison.json'}
    for dataset, codes in [('dev', [r['code'] for r in dev['summary']['last']]),
                           ('estr', [r['code'] for r in estr['summary']])]:
        for code in codes:
            for seed in SEEDS:
                directory = folder(code, seed)
                expected = directory / 'last-dev-predictions.jsonl' if dataset == 'dev' else ESTR / f'{code}-seed{seed}-predictions.jsonl'
                job = dict(dataset=dataset, code=code, seed=seed, size='tiny', view='lr' if dataset == 'dev' else 'native',
                           checkpoint=str((directory / 'last.pth').relative_to(ROOT)),
                           expected=str(expected.relative_to(ROOT)))
                jobs.append(job)
                files.update([directory / p for p in ['last.pth', 'config.json', 'events.jsonl', 'completed.json']])
                files.add(expected)
    for size in ['tiny', 'base']:
        for dataset, view in [('dev', 'hr'), ('dev', 'lr'), ('estr', 'native')]:
            jobs.append(dict(dataset=dataset, code='Teacher-' + size, seed=None, size=size, view=view,
                             checkpoint=f'weights/{size}/best.pth'))
        files.update([ROOT / f'weights/{size}/{name}' for name in ['best.pth', 'config.yml']])
    files.update(ROOT / p for p in ['reproduction/textzoom/train.py', 'reproduction/textzoom/reliability.py',
        'reproduction/textzoom/base_curriculum/train.py', 'reproduction/textzoom/aligned/components.py',
        'reproduction/common.py', 'reproduction/results/textzoom/data-audit.json',
        'reproduction/results/estr/base-curriculum-20261113/protocol.json'])
    protected = {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}
    protocol = dict(created_at=time.time(), posthoc=True, no_training=True, no_model_selection=True,
        datasets=['reused Dev837', 'already score-exposed ESTR60'], jobs=jobs, protected=protected,
        inference='Frozen eval/inference_mode FP32; exact official native MSR and original evaluation shape batches; decoder FC logits captured before softmax.',
        measures=['frame blank posterior', 'argmax blank occupancy', 'frame entropy', 'own-transcript confidence',
                  'GT CTC NLL per supported raw-label character', 'expected collapsed transcript length'],
        teacher_mc='256 independent CTC paths per image, fixed private RNG; inference FP32 diagnostic, not the original training BF16 draws.',
        strata=dict(word_length=['1-4', '5-7', '8+'], baseline_edits=['0', '1', '2+'], teacher_confidence_threshold=.9),
        limits=['Observational fixed-endpoint probes cannot establish training-gradient causation.',
                'No untouched test data; no new algorithm, training, or checkpoint choice.',
                'Frame entropy is not character-aligned uncertainty; blank is an ordinary CTC symbol.'])
    target = OUT / 'probe-protocol.json'
    if not target.exists():
        save(target, protocol)
    existing = read(target)
    assert existing['protected'] == protected and existing['jobs'] == jobs
    return existing


def input_batches():
    loader = DataLoader(OfficialPairs('dev', augment=False), batch_size=128, num_workers=2, collate_fn=collate)
    dev = [g for batch in loader for g in batch]
    groups = {}
    resizer = OfficialPairs('dev', augment=False).resizer
    for r in read(ESTR / 'protocol.json')['images']:
        with Image.open(ROOT / r['image_path']) as image:
            image = image.convert('RGB')
            ratio = max(1, min(12, round(image.width / image.height)))
            value = resizer.resize_norm_img({'image': image}, ratio, padding=False)['image']
        groups.setdefault(tuple(value.shape), []).append((r, value))
    estr = []
    for group in groups.values():
        for offset in range(0, len(group), 32):
            batch = group[offset:offset + 32]
            estr.append(dict(native=torch.stack([v for r, v in batch]),
                             id=[r['sample_id'] for r, v in batch], word=[r['ground_truth'] for r, v in batch]))
    return dict(dev=dev, estr=estr)


@torch.inference_mode()
def probe(job, batches):
    name = f"{job['dataset']}-{job['code']}-seed{job['seed']}-{job['view']}"
    path = OUT / (name + '.jsonl.gz')
    if path.exists():
        return
    model, _, decoder = ctc_model(job['size'], ROOT / job['checkpoint'])
    model = model.cuda().eval().requires_grad_(False)
    cache = {}
    model.decoder.fc.register_forward_hook(lambda m, i, o: cache.update(raw=o))
    generator = torch.Generator(device='cuda').manual_seed(int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
    result = []
    allowed = set(decoder.character[1:])
    for g in batches[job['dataset']]:
        output = model(g[job['view']].cuda())
        raw = cache.pop('raw').float()
        assert raw.shape == output.shape and torch.isfinite(raw).all()
        logp, p = raw.log_softmax(-1), raw.softmax(-1)
        words = decode_logits(output, decoder.character)
        confidence = sequence_confidence(raw)
        labels, lengths = encode([''.join(c for c in w if c in allowed) for w in g['word']], decoder.character, 'cuda')
        steps = torch.full_like(lengths, raw.shape[1])
        nll = torch.nn.functional.ctc_loss(logp.transpose(0, 1), labels, steps, lengths, reduction='none', zero_infinity=False)
        previous = torch.nn.functional.pad(p[:, :-1, 1:], (0, 0, 1, 0))
        expected_length = (p[:, :, 1:] * (1 - previous)).sum((1, 2))
        metrics = dict(blank_mean=p[:, :, 0].mean(1), blank_argmax_fraction=(raw.argmax(-1) == 0).float().mean(1),
                       frame_entropy=-(p * logp).sum(-1).mean(1), confidence=confidence,
                       expected_collapsed_length=expected_length, gt_nll_per_char=nll / lengths.clamp_min(1))
        if job['code'].startswith('Teacher-'):
            b, t, c = p.shape
            paths = torch.multinomial(p.reshape(-1, c), 256, replacement=True, generator=generator).reshape(b, t, 256).permute(0, 2, 1)
            keep = paths != 0
            keep[:, :, 1:] &= paths[:, :, 1:] != paths[:, :, :-1]
            sampled_lengths = keep.sum(-1).float()
            inverse = sampled_lengths.clamp_min(1).reciprocal()
            metrics.update(mc_mean_length=sampled_lengths.mean(1),
                           inverse_length_weighted_mean=(inverse * sampled_lengths).sum(1) / inverse.sum(1),
                           mc_empty_fraction=(sampled_lengths == 0).float().mean(1))
        values = {k: v.cpu().tolist() for k, v in metrics.items()}
        for i, (key, gt, word) in enumerate(zip(g['id'], g['word'], words)):
            result.append(dict(sample_id=key, ground_truth=gt, prediction=word, time_steps=raw.shape[1],
                **{k: v[i] if torch.isfinite(torch.tensor(v[i])) else None for k, v in values.items()}))
    result.sort(key=lambda r: r['sample_id'])
    assert len(result) == len({r['sample_id'] for r in result}) == (837 if job['dataset'] == 'dev' else 60)
    if job.get('expected'):
        expected = {r['sample_id']: r for r in records(ROOT / job['expected'])}
        assert all(r['ground_truth'] == expected[r['sample_id']]['ground_truth'] and
                   r['prediction'] == expected[r['sample_id']]['prediction'] for r in result), name
    with gzip.open(path, 'wt') as f:
        for row in result:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(dict(job=name, samples=len(result), historical_predictions_exact=bool(job.get('expected')))), flush=True)
    del model
    torch.cuda.empty_cache()


def main():
    with (ROOT / 'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = gpu_state(GPUS[0])
        assert not state['processes'] and state['memory_mib'] < 1024 and state['utilization_percent'] < 5
        protocol = prepare()
        save(OUT / 'gpu-check.json', state)
        torch.set_num_threads(2)
        batches = input_batches()
        for job in protocol['jobs']:
            probe(job, batches)
        for p, expected in protocol['protected'].items():
            assert sha(ROOT / p) == expected, p
        save(OUT / 'probe-completed.json', dict(status='complete', jobs=len(protocol['jobs']),
             historical_prediction_models_reproduced=48, historical_inputs_unchanged=True, no_training=True, completed_at=time.time()))


if __name__ == '__main__':
    main()
