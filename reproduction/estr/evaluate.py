"""One fixed, versioned ESTR evaluation; no training or score-based selection."""
import csv
import fcntl
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein

from reproduction.common import ROOT, ctc_model
from reproduction.textzoom.aligned.components import OfficialPairs
from reproduction.textzoom.data import normalize
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.evaluate import decode_logits
from reproduction.textzoom.order_controls.run import GPUS, gpu_state
from reproduction.textzoom.paired_comparison import intervals

OUT = ROOT / 'reproduction/results/estr/fixed-20261113'
REGISTER = ROOT / 'reproduction/results/textzoom/explore70-v1/independent-validation-register.json'
PARENTS = {
    'Aligned-E1': 'textzoom-aligned', 'Domain-L': 'textzoom-domain',
    'StageAux-S1': 'textzoom-staged-aux', 'Order-Reverse': 'textzoom-order',
    'End-HMH': 'textzoom-endpoint', 'AQ-Rank': 'textzoom-explore70',
    'AQ-Shuffle': 'textzoom-explore70',
}


def score(prediction, ground_truth):
    p, g = normalize(prediction), normalize(ground_truth)
    if not g:
        raise ValueError('An empty normalized label requires an explicit new protocol')
    return dict(correct=p == g, edits=Levenshtein.distance(p, g), characters=len(g),
                strict_correct=prediction == ground_truth,
                lowercase_correct=prediction.lower() == ground_truth.lower())


def checkpoints():
    rows = [dict(code='Official-' + size, seed=None, size=size,
                 checkpoint=f'weights/{size}/best.pth', kind='published') for size in ['tiny', 'base']]
    for code, parent in PARENTS.items():
        for seed in [42, 43, 44]:
            rows.append(dict(code=code, seed=seed, size='tiny', kind='last',
                             checkpoint=f'reproduction/runs/{parent}/{code}-seed{seed}/last.pth'))
    return rows


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    register = read(REGISTER)
    base = ROOT / register['path']
    for row in register['files']:
        assert sha(base / row['name']) == row['sha256'], row['name']
    annotation = [json.loads(line) for line in (base / 'test_real.jsonl').read_text().splitlines()]
    images = {p.name: p for p in (base / 'images').rglob('*.png')}
    assert len(annotation) == len(images) == len({r['id'] for r in annotation}) == 60
    rows = []
    for r in annotation:
        image = images[Path(r['low_light']).name]
        rows.append(dict(sample_id=r['id'], ground_truth=r['label'],
                         image_path=str(image.relative_to(ROOT)), sha256=sha(image)))
    if not (OUT / 'protocol.json').exists():
        models = checkpoints()
        for m in models:
            m['checkpoint_sha256'] = sha(ROOT / m['checkpoint'])
        save(OUT / 'protocol.json', dict(
            registered_at=time.time(), authorization='User explicitly requested ESTR testing; historical sealed register preserved as a snapshot.',
            source=register['source'], revision=register['revision'],
            remote_revision_checked='619e3c1d3bb27135da785b77d3c414a946e37000',
            dataset='ESTR/test_real', condition='native_low_light', images=rows, checkpoints=models,
            inference='FP32 eval/inference_mode, official MSR adapter from native image ratio; no augmentation; greedy CTC; no lexicon/TTA',
            scoring='Primary: lowercase ASCII alphanumeric exact word and pooled CER. Raw strict and lowercase-only word sensitivity also reported. All 60 included.',
            selection='Published official checkpoints and fixed epoch30 Last; chosen before ESTR scores; no ESTR algorithm selection.',
            comparisons=[['AQ-Rank', 'AQ-Shuffle'], ['AQ-Rank', 'Domain-L'], ['Order-Reverse', 'Domain-L'], ['End-HMH', 'StageAux-S1']],
            limits=['60 crops; scene IDs unavailable.', 'Cross-illumination evaluation, not direct confirmation of real-LR generalization.',
                    'Pretraining/source overlap unresolved; cannot claim fully independent data.',
                    'After this score exposure, future changes informed by these results need another untouched evaluation source.'],
            source_sha256=sha(Path(__file__)), historical_register_sha256=sha(REGISTER)))
    protocol = read(OUT / 'protocol.json')
    assert protocol['images'] == rows
    assert protocol['source_sha256'] == sha(Path(__file__)), 'Evaluation source changed after registration'
    for m in protocol['checkpoints']:
        assert sha(ROOT / m['checkpoint']) == m['checkpoint_sha256']
    return protocol


@torch.inference_mode()
def evaluate_one(item, groups, records):
    name = item['code'] + (f"-seed{item['seed']}" if item['seed'] is not None else '')
    target = OUT / f'{name}.json'
    if target.exists():
        result = read(target)
        assert result['checkpoint_sha256'] == item['checkpoint_sha256']
        return result
    model, _, decoder = ctc_model(item['size'], ROOT / item['checkpoint'])
    model = model.cuda().eval().requires_grad_(False)
    assert all(not p.requires_grad for p in model.parameters())
    predictions = []
    for group in groups.values():
        for offset in range(0, len(group), 32):
            batch = group[offset:offset + 32]
            logits = model(torch.stack([x[1] for x in batch]).cuda())
            assert torch.isfinite(logits).all()
            words = decode_logits(logits, decoder.character)
            for (key, _), word in zip(batch, words):
                row = records[key]
                predictions.append({**row, 'prediction': word, **score(word, row['ground_truth'])})
    predictions.sort(key=lambda x: x['sample_id'])
    assert len(predictions) == len({r['sample_id'] for r in predictions}) == 60
    metrics = dict(dataset='ESTR/test_real', condition='native_low_light', samples=60, dataset_samples=60, partial=False)
    for key in ['correct', 'edits', 'characters', 'strict_correct', 'lowercase_correct']:
        metrics[key] = sum(r[key] for r in predictions)
    metrics.update(accuracy=metrics['correct'] / 60, cer=metrics['edits'] / metrics['characters'],
                   strict_accuracy=metrics['strict_correct'] / 60, lowercase_accuracy=metrics['lowercase_correct'] / 60)
    prediction_path = OUT / f'{name}-predictions.jsonl'
    prediction_path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in predictions))
    result = dict(experiment=name, code=item['code'], seed=item['seed'], checkpoint_kind=item['kind'],
                  checkpoint=item['checkpoint'], checkpoint_sha256=item['checkpoint_sha256'],
                  protocol='ESTR-native-MSR-greedy-fp32-v1', predictions_file=str(prediction_path.relative_to(ROOT)), rows=[metrics])
    save(target, result)
    print(json.dumps(dict(experiment=name, **metrics)), flush=True)
    del model
    torch.cuda.empty_cache()
    return result


def summarize(results, protocol):
    summary = []
    for code in dict.fromkeys(r['code'] for r in results):
        selected = [r for r in results if r['code'] == code]
        row = dict(code=code, n=len(selected), seeds=[r['seed'] for r in selected])
        for key in ['accuracy', 'cer', 'strict_accuracy', 'lowercase_accuracy']:
            values = [100 * r['rows'][0][key] for r in selected]
            row[key + '_mean'] = statistics.mean(values)
            row[key + '_std'] = statistics.stdev(values) if len(values) > 1 else None
        summary.append(row)
    comparisons = []
    for candidate, control in protocol['comparisons']:
        edit_rows, word_rows = [], []
        for seed in [42, 43, 44]:
            def load(code):
                p = OUT / f'{code}-seed{seed}-predictions.jsonl'
                return [json.loads(line) for line in p.read_text().splitlines()]
            a, b = load(candidate), load(control)
            assert [r['sample_id'] for r in a] == [r['sample_id'] for r in b]
            lengths = np.array([r['characters'] for r in a])
            edit_rows.append([y['edits'] - x['edits'] for x, y in zip(a, b)])
            word_rows.append([int(x['correct']) - int(y['correct']) for x, y in zip(a, b)])
        comparisons.append(dict(candidate=candidate, control=control,
                                statistics=intervals(np.array(edit_rows), np.array(word_rows), lengths)))
    save(OUT / 'comparison.json', dict(status='complete', dataset='ESTR/test_real', samples=60,
                                      summary=summary, comparisons=comparisons, limits=protocol['limits']))
    with (OUT / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    lines = ['# ESTR 固定检查点测试（2026-11-13）', '',
             '全量60张真实夜间文字裁剪。所有模型仅接收原始低光图像；固定MSR及贪心CTC。',
             '微调模型固定第30轮Last，官方权重为发布版本。主指标小写英数归一化，另报大小写/符号敏感结果。', '',
             '| 方法 | 种子数 | 词准确率% | CER% | 原文严格词准% |', '|---|---:|---:|---:|---:|']
    for r in summary:
        def fmt(key):
            value = f"{r[key + '_mean']:.3f}"
            return value + (f" ± {r[key + '_std']:.3f}" if r[key + '_std'] is not None else '')
        lines.append(f"| {r['code']} | {r['n']} | {fmt('accuracy')} | {fmt('cer')} | {fmt('strict_accuracy')} |")
    lines += ['', '## 配对比较（正值表示候选改善）', '']
    for c in comparisons:
        s = c['statistics']
        lines.append(f"- {c['candidate']} vs {c['control']}：词准{s['word_improvement_pp']:+.3f}pp，CER改善{s['cer_improvement_pp']:+.3f}pp；CER交叉bootstrap区间{s['crossed_seed_image_ci95']['cer']}。")
    lines += ['', '## 解释范围', '', *['- ' + x for x in protocol['limits']],
              '- 同一60张图被多个种子重复评分，不是180张独立图；一个词对应1.667个百分点。',
              '- 本次分数不得用于挑选新的课程、教师、超参数或检查点。历史封存登记保持不变，本次授权与暴露记录另存。']
    (OUT / '中文测试报告.md').write_text('\n'.join(lines) + '\n')


def main():
    protocol = prepare()
    with (ROOT / 'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = gpu_state(GPUS[0])
        assert not state['processes'] and state['memory_mib'] < 1024 and state['utilization_percent'] < 5
        save(OUT / 'gpu-check.json', state)
        torch.set_num_threads(2)
        resizer = OfficialPairs('dev', augment=False).resizer
        records = {r['sample_id']: r for r in protocol['images']}
        groups = {}
        for r in protocol['images']:
            with Image.open(ROOT / r['image_path']) as im:
                im = im.convert('RGB')
                ratio = max(1, min(12, round(im.width / im.height)))
                transformed = resizer.resize_norm_img({'image': im}, ratio, padding=False)
                assert transformed is not None, r['sample_id']
                value = transformed['image']
            groups.setdefault(tuple(value.shape), []).append((r['sample_id'], value))
        results = [evaluate_one(item, groups, records) for item in protocol['checkpoints']]
        summarize(results, protocol)
        for item in protocol['checkpoints']:
            assert sha(ROOT / item['checkpoint']) == item['checkpoint_sha256']
        assert sha(REGISTER) == protocol['historical_register_sha256']
        save(OUT / 'completed.json', dict(status='complete', evaluations=len(results), unique_images=60,
                                         no_training=True, model_selection_allowed=False, inputs_unchanged=True,
                                         historical_register_unchanged=True, exposure='ESTR scores now exposed on explicit user request', completed_at=time.time()))


if __name__ == '__main__':
    main()
