"""Authorized, fixed-Last extension of the already exposed ESTR evaluation."""
import csv
import fcntl
import json
import shutil
import time
from pathlib import Path

import torch
from PIL import Image

from reproduction.estr import evaluate as shared
from reproduction.textzoom.aligned.components import OfficialPairs
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.order_controls.run import GPUS, gpu_state
from reproduction.visualization.plot_curriculum_results import plot

ROOT = shared.ROOT
OLD = shared.OUT
OUT = ROOT / 'reproduction/results/estr/base-curriculum-20261113'
CODES = ['KD-Reverse-Base', 'KD-Reverse-Tiny', 'KD-HMH-Base', 'KD-S1-Base']
REFERENCES = ['Order-Reverse', 'End-HMH', 'StageAux-S1']
SEEDS = [42, 43, 44]
PAIRS = [(code, 'Order-Reverse') for code in CODES] + [
    ('KD-Reverse-Base', 'KD-Reverse-Tiny'),
    ('KD-HMH-Base', 'End-HMH'), ('KD-S1-Base', 'StageAux-S1')]


def predictions(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired(a, b):
    assert len(a) == len(b) == 60
    assert [r['sample_id'] for r in a] == [r['sample_id'] for r in b]
    for left, right in zip(a, b):
        for key in ['ground_truth', 'sha256', 'characters']:
            assert left[key] == right[key], (left['sample_id'], key)
    characters = sum(r['characters'] for r in a)
    gained = sum(x['correct'] and not y['correct'] for x, y in zip(a, b))
    lost = sum(y['correct'] and not x['correct'] for x, y in zip(a, b))
    edits = sum(y['edits'] - x['edits'] for x, y in zip(a, b))
    return dict(word_gain_pp=100 * (gained - lost) / 60,
                cer_improvement_pp=100 * edits / characters,
                new_correct=gained, lost_correct=lost, edit_reduction=edits)


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    old = read(OLD / 'protocol.json')
    assert read(OLD / 'completed.json')['status'] == 'complete'
    assert old['source_sha256'] == sha(Path(shared.__file__))
    protected = {str(p.relative_to(ROOT)): sha(p) for p in OLD.iterdir() if p.is_file()}
    protected[str(shared.REGISTER.relative_to(ROOT))] = sha(shared.REGISTER)
    register = read(shared.REGISTER)
    for record in register['files']:
        assert sha(ROOT / register['path'] / record['name']) == record['sha256']
    for image in old['images']:
        assert sha(ROOT / image['image_path']) == image['sha256']
    models = []
    for code in CODES:
        for seed in SEEDS:
            directory = ROOT / f'reproduction/runs/textzoom-base-curriculum/{code}-seed{seed}'
            completed = read(directory / 'completed.json')
            assert completed['epochs'] == 30 and completed['global_step'] == 3900
            assert not completed['smoke'] and completed['teacher_unchanged'] and completed['student_updated']
            checkpoint = directory / 'last.pth'
            models.append(dict(code=code, seed=seed, size='tiny', kind='last',
                               checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=sha(checkpoint)))
    references = []
    for code in REFERENCES:
        for seed in SEEDS:
            name = f'{code}-seed{seed}'
            result = read(OLD / f'{name}.json')
            assert sha(ROOT / result['checkpoint']) == result['checkpoint_sha256']
            assert result['checkpoint_kind'] == 'last' and result['protocol'] == 'ESTR-native-MSR-greedy-fp32-v1'
            source = ROOT / result['predictions_file']
            assert len(predictions(source)) == 60
            target = OUT / source.name
            if not target.exists():
                shutil.copyfile(source, target)
            assert sha(source) == sha(target)
            references.append(result)
    protocol = dict(
        registered_at=time.time(),
        authorization='User selected: evaluate all 12 fixed Last models on exposed ESTR; compare paired seeds with reverse course; report only, no tuning.',
        source=old['source'], revision=old['revision'], dataset=old['dataset'], condition=old['condition'],
        images=old['images'], checkpoints=models, comparisons=PAIRS,
        reference_reports=[str((OLD / f"{r['experiment']}.json").relative_to(ROOT)) for r in references],
        inference=old['inference'], scoring=old['scoring'],
        selection='All 12 completed epoch-30 Last checkpoints fixed before this extension; no ESTR selection, training, or tuning.',
        limits=old['limits'] + ['ESTR scores were already exposed before this extension; this is a descriptive transfer check, not a fresh blind test.'],
        source_sha256=sha(Path(__file__)), shared_evaluator_sha256=sha(Path(shared.__file__)),
        predecessor_protocol_sha256=sha(OLD / 'protocol.json'), protected_originals=protected)
    if not (OUT / 'protocol.json').exists():
        save(OUT / 'protocol.json', protocol)
    recorded = read(OUT / 'protocol.json')
    for key in ['images', 'checkpoints', 'source_sha256', 'shared_evaluator_sha256', 'protected_originals']:
        assert recorded[key] == protocol[key], key
    assert [tuple(p) for p in recorded['comparisons']] == PAIRS
    return recorded, references


def summarize(results, protocol):
    shared.summarize(results, protocol)
    comparison = read(OUT / 'comparison.json')
    comparison.update(new_models_included=True, new_evaluations=12, reused_evaluations=9,
                      checkpoint_kind='last', score_exposed=True, algorithm_selection_allowed=False,
                      fresh_blind_test_eligible=False)
    seed_rows = []
    for result in results:
        metric = result['rows'][0]
        seed_rows.append(dict(code=result['code'], seed=result['seed'],
                              **{k: metric[k] for k in ['samples', 'correct', 'edits', 'characters']},
                              accuracy=100 * metric['accuracy'], cer=100 * metric['cer'],
                              strict_accuracy=100 * metric['strict_accuracy']))
    comparison['rows'] = seed_rows
    paired_rows = []
    for c in comparison['comparisons']:
        c['key'] = c['candidate'] + '__' + c['control']
        c['seeds'] = SEEDS
        c['per_seed'] = []
        for seed in SEEDS:
            a, b = [predictions(OUT / f'{code}-seed{seed}-predictions.jsonl')
                    for code in [c['candidate'], c['control']]]
            values = dict(seed=seed, **paired(a, b))
            c['per_seed'].append(values)
            paired_rows.append(dict(candidate=c['candidate'], control=c['control'], **values))
        for key in ['word_gain_pp', 'cer_improvement_pp']:
            aggregate = 'word_improvement_pp' if key == 'word_gain_pp' else key
            assert abs(sum(r[key] for r in c['per_seed']) / 3 - c['statistics'][aggregate]) < 1e-9
    for result in results:
        rows = predictions(OUT / f"{result['experiment']}-predictions.jsonl")
        assert len({r['sample_id'] for r in rows}) == 60
        assert sum(r['characters'] for r in rows) == 380
        assert paired(rows, rows)['edit_reduction'] == 0
        for row in rows:
            scores = shared.score(row['prediction'], row['ground_truth'])
            assert all(row[k] == v for k, v in scores.items())
        assert sum(r['edits'] for r in rows) == result['rows'][0]['edits']
    save(OUT / 'comparison.json', comparison)
    for filename, rows in [('metrics-per-seed.csv', seed_rows), ('paired-differences.csv', paired_rows)]:
        with (OUT / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    report = OUT / '中文测试报告.md'
    text = report.read_text().replace('# ESTR 固定检查点测试（2026-11-13）', '# Base→Tiny 课程蒸馏：ESTR 固定 Last 补测（2026-11-13）')
    text = text.replace('微调模型固定第30轮Last，官方权重为发布版本。', '新增12个模型全部固定第30轮Last，复用9个无KD课程的原始预测；未重新训练或选择模型。')
    text += '\n## 逐种子配对变化（正值均表示改善）\n\n| 候选 | 对照 | 种子 | 词准变化pp | CER改善pp | 新增正确 | 丢失正确 | 减少编辑数 |\n|---|---|---:|---:|---:|---:|---:|---:|\n'
    for r in paired_rows:
        text += f"| {r['candidate']} | {r['control']} | {r['seed']} | {r['word_gain_pp']:+.3f} | {r['cer_improvement_pp']:+.3f} | {r['new_correct']} | {r['lost_correct']} | {r['edit_reduction']:+d} |\n"
    text += '\nESTR 与 Dev837 分开报告。ESTR 已暴露、仅60张，不能推翻开发集上的负结果，也不能据此重新挑选算法；跨种子重复不是新增独立样本。\n'
    report.write_text(text)
    plot(OUT / 'comparison.json', estr=True)


def main():
    with (ROOT / 'logs/textzoom-suite.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol, references = prepare()
        state = gpu_state(GPUS[0])
        assert not state['processes'] and state['memory_mib'] < 1024 and state['utilization_percent'] < 5
        save(OUT / 'gpu-check.json', state)
        shared.OUT = OUT
        torch.set_num_threads(2)
        resizer = OfficialPairs('dev', augment=False).resizer
        records = {r['sample_id']: r for r in protocol['images']}
        groups = {}
        for r in protocol['images']:
            with Image.open(ROOT / r['image_path']) as image:
                image = image.convert('RGB')
                ratio = max(1, min(12, round(image.width / image.height)))
                transformed = resizer.resize_norm_img({'image': image}, ratio, padding=False)
                assert transformed is not None, r['sample_id']
                value = transformed['image']
            groups.setdefault(tuple(value.shape), []).append((r['sample_id'], value))
        new = [shared.evaluate_one(item, groups, records) for item in protocol['checkpoints']]
        summarize(references + new, protocol)
        for item in protocol['checkpoints']:
            assert sha(ROOT / item['checkpoint']) == item['checkpoint_sha256']
        for path, expected in protocol['protected_originals'].items():
            assert sha(ROOT / path) == expected, path
        save(OUT / 'completed.json', dict(status='complete', evaluations=12, reused_evaluations=9,
             unique_images=60, no_training=True, model_selection_allowed=False, inputs_unchanged=True,
             historical_register_unchanged=True, original_estr_files_unchanged=True, completed_at=time.time()))
        save(OUT / 'exposure-ledger.json', dict(dataset=protocol['dataset'], revision=protocol['revision'],
             score_exposed=True, fresh_blind_test_eligible=False, algorithm_selection_allowed=False,
             evaluations=12, reused_evaluations=9, unique_images=60, authorized_by=protocol['authorization'],
             protocol=str((OUT / 'protocol.json').relative_to(ROOT)),
             completed=str((OUT / 'completed.json').relative_to(ROOT)), created_at=time.time()))


if __name__ == '__main__':
    main()
