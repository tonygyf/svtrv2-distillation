"""Pre-specified paired review; no score-driven algorithm changes."""
import csv
import json
import statistics
import numpy as np
from reproduction.textzoom.e3_pilot import read, save
from reproduction.textzoom.paired_comparison import intervals
from reproduction.analysis.blank_audit.registry import OUT, SEEDS, guard
from reproduction.analysis.blank_audit.infer import name


def records(path): return {r['sample_id']: r for r in map(json.loads, path.read_text().splitlines())}


def comparison(candidate, control, seeds, dataset, a_label=None, b_label=None, difficulty=None):
    edits = []; words = []; per_seed = []
    for seed in seeds:
        def load(code, label):
            suffix = f'-{label}' if label else ''
            return records(OUT / dataset / f'{code}-seed{seed}{suffix}-predictions.jsonl')
        a, b = load(candidate, a_label), load(control, b_label)
        assert a.keys() == b.keys()
        keys = sorted(k for k in a if difficulty is None or k.startswith(f'test/{difficulty}/'))
        assert all(a[k]['ground_truth'] == b[k]['ground_truth'] for k in keys)
        lengths = np.array([a[k]['characters'] for k in keys])
        e = np.array([b[k]['edits'] - a[k]['edits'] for k in keys], float)
        w = np.array([int(a[k]['correct']) - int(b[k]['correct']) for k in keys], float)
        edits.append(e); words.append(w)
        per_seed.append(dict(seed=seed, word_gain_pp=100*w.mean(), cer_improvement_pp=100*e.sum()/lengths.sum(),
            **{k+'_change':sum(a[x][k]-b[x][k] for x in keys) for k in
               ['deletions', 'substitutions', 'insertions', 'predicted_characters']}))
    return dict(candidate=candidate, control=control, dataset=dataset, difficulty=difficulty,
                candidate_variant=a_label, control_variant=b_label, per_seed=per_seed,
                statistics=intervals(np.array(edits), np.array(words), lengths)), (np.array(edits), np.array(words), lengths)


def export(name_, rows):
    with (OUT / name_).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rows)


def summary(values, keys):
    return {key+'_'+suffix: fn(r[key] for r in values) for key in keys for suffix, fn in
            [('mean', statistics.mean), ('std', statistics.stdev)]}


def task_a(protocol):
    rows = []; summaries = []
    for info in protocol['task_a']:
        result = read(OUT / 'test' / f'{name(info)}.json')
        for difficulty, m in [('overall', result['metrics']), *result['by_difficulty'].items()]:
            rows.append(dict(code=info['code'], seed=info['seed'], difficulty=difficulty, **m))
    for code in dict.fromkeys(r['code'] for r in rows):
        for difficulty in ['overall', 'easy', 'medium', 'hard']:
            chosen = [r for r in rows if r['code'] == code and r['difficulty'] == difficulty]
            summaries.append(dict(code=code, difficulty=difficulty, n=len(chosen),
                                 **summary(chosen, ['accuracy', 'cer', 'deletions', 'substitutions', 'insertions'])))
    pairs = []; interactions = []
    for difficulty in [None, 'easy', 'medium', 'hard']:
        arrays = []
        for mode in ['Default', 'Zero']:
            pair, values = comparison(f'DP{mode}-DualLR', f'DP{mode}-E1', SEEDS, 'test', difficulty=difficulty)
            pairs.append(pair); arrays.append(values)
        assert np.array_equal(arrays[0][2], arrays[1][2])
        e = arrays[0][0] - arrays[1][0]; w = arrays[0][1] - arrays[1][1]
        interactions.append(dict(difficulty=difficulty, interpretation='Default Dual-E1 improvement minus zero Dual-E1 improvement; positive favors a DropPath-related pattern.',
            statistics=intervals(e, w, arrays[0][2]),
            per_seed=[dict(seed=s, cer_interaction_pp=float(100*e[i].sum()/arrays[0][2].sum()),
                           word_interaction_pp=float(100*w[i].mean())) for i, s in enumerate(SEEDS)]))
    for difficulty in [None, 'easy', 'medium', 'hard']:
        pair, _ = comparison('Consistency-DualLR', 'DPDefault-DualLR', SEEDS[:3], 'test', difficulty=difficulty)
        pairs.append(pair)
    d, z = pairs[0]['statistics'], pairs[1]['statistics']
    passed = d['cer_improvement_pp'] >= .15 and d['conditional_image_ci95']['cer'][0] > 0 and z['conditional_image_ci95']['cer'][0] <= 0 <= z['conditional_image_ci95']['cer'][1]
    result = dict(status='complete', score_exposed=True, blind_test=False, rows=rows, summary=summaries,
                  comparisons=pairs, interactions=interactions, passes_fixed_test_review_rule=passed,
                  primary_ci='paired-image conditional on these fitted checkpoints; does not cover training seed uncertainty')
    save(OUT / 'test-comparison.json', result); export('test-metrics.csv', rows)
    export('test-paired.csv', [dict(candidate=p['candidate'], control=p['control'], difficulty=p['difficulty'], **r) for p in pairs for r in p['per_seed']])
    lines = ['# 已暴露 TextZoom Test4373：23个固定Last统一复核', '',
        '20个2×2检查点（每格五种子）及3个一致性检查点。全部固定第30轮Last，官方MSR、FP32、贪心CTC；没有模型选择或训练。', '',
        '| 方法 | 种子数 | 词准% ± SD | CER% ± SD | 删除均值 |', '|---|---:|---:|---:|---:|']
    for r in summaries:
        if r['difficulty'] == 'overall': lines.append(f"| {r['code']} | {r['n']} | {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f} | {r['cer_mean']:.3f} ± {r['cer_std']:.3f} | {r['deletions_mean']:.1f} |")
    lines += ['', '| 比较（候选−对照，CER为改善） | 词准pp | CER改善pp | CER图像95%区间 | CER改善种子 |', '|---|---:|---:|---|---:|']
    for p in pairs:
        if p['difficulty'] is not None: continue
        s = p['statistics']; lo, hi = s['conditional_image_ci95']['cer']
        lines.append(f"| {p['candidate']} / {p['control']} | {s['word_improvement_pp']:+.3f} | {s['cer_improvement_pp']:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {s['cer_improved_seeds']}/{s['n_seeds']} |")
    inter = interactions[0]['statistics']
    lines += ['', f"交互项：词准{inter['word_improvement_pp']:+.3f}pp，CER改善{inter['cer_improvement_pp']:+.3f}pp；图像区间{inter['conditional_image_ci95']['cer']}，交叉种子/图像区间{inter['crossed_seed_image_ci95']['cer']}。",
        f"预登记统一复核判据：{'达到' if passed else '未达到'}。判据只检查默认列CER≥0.15pp且图像区间不含0、关闭列区间含0；不等于证明因果机制。", '',
        'easy/medium/hard、逐种子正负号与完整区间见CSV/JSON。图像bootstrap把同一图片的种子结果先平均，不把5×4373当独立样本；另报交叉种子/图像区间。',
        'Test分数过去已暴露，不能称盲测。缺乏场景ID，图像区间忽略场景相关；多重比较未校正。BN双更新单独不足以解释开发集模式，但仍未单独隔离BN与DropPath交互。']
    (OUT / '步骤A-测试集统一复核.md').write_text('\n'.join(lines)+'\n')
    return result


def task_b(protocol):
    metrics_rows = []; pairs = []; conclusions = []; fits = []
    for info in protocol['controls'] + protocol['task_b']:
        calibration = read(OUT / 'calibration' / f'{name(info)}.json')
        if 'control' in info:
            fits.append(dict(code=info['code'], seed=info['seed'], control=info['control'], b=calibration['b'],
                train_raw_ratio=calibration['train']['length_ratio'], train_target_ratio=calibration['target_length_ratio'],
                train_fitted_ratio=calibration['calibrated_predicted_characters']/calibration['train']['characters'],
                absolute_character_gap=calibration['absolute_character_gap'], exact_match=calibration['exact_match'],
                target_in_reachable_range=calibration['target_in_reachable_range']))
        for dataset in ['dev', 'estr']:
            value = read(OUT / dataset / f'{name(info)}.json')
            for variant in ['raw', 'calibrated']:
                metrics_rows.append(dict(dataset=dataset, code=info['code'], seed=info['seed'], variant=variant,
                    b=0 if variant == 'raw' else value['b'], historical_raw_exact=value['historical_raw_predictions_exact'],
                    blank_mean=value['blank_mean'][variant], **value[variant]))
    codes = list(dict.fromkeys(r['code'] for r in protocol['task_b']))
    for code in codes:
        control = next(r['control'] for r in protocol['task_b'] if r['code'] == code)
        for dataset in ['dev', 'estr']:
            for a, b, va, vb in [(code, control, 'raw', 'raw'), (code, control, 'calibrated', 'raw'), (code, code, 'calibrated', 'raw')]:
                pair, _ = comparison(a, b, SEEDS[:3], dataset, va, vb); pairs.append(pair)
            raw_control, cal_control, cal_raw = pairs[-3:]
            deletion_change = statistics.mean(r['deletions_change'] for r in cal_raw['per_seed'])
            deletion_vs_control = statistics.mean(r['deletions_change'] for r in cal_control['per_seed'])
            improved = cal_control['statistics']['cer_improvement_pp'] >= .15
            label = '删除回落且相对无KD的CER改善达到0.15pp' if deletion_change < 0 and improved else '删除回落，但CER相对无KD未达到预设改善门槛' if deletion_change < 0 else '本校准未降低平均删除错误'
            conclusions.append(dict(code=code, control=control, dataset=dataset,
                deletion_change_vs_raw=deletion_change, deletion_change_vs_no_kd=deletion_vs_control,
                deletion_reduced_seeds=sum(r['deletions_change']<0 for r in cal_raw['per_seed']),
                cer_improvement_vs_no_kd=cal_control['statistics']['cer_improvement_pp'],
                word_gain_vs_no_kd=cal_control['statistics']['word_improvement_pp'],
                label=label, new_training_authorized=False))
    summaries = []
    for dataset in ['dev', 'estr']:
        for code in dict.fromkeys(r['code'] for r in metrics_rows):
            for variant in ['raw', 'calibrated']:
                chosen = [r for r in metrics_rows if (r['dataset'], r['code'], r['variant']) == (dataset, code, variant)]
                summaries.append(dict(dataset=dataset, code=code, variant=variant,
                    **summary(chosen, ['accuracy', 'cer', 'deletions', 'substitutions', 'insertions', 'length_ratio', 'blank_mean'])))
    result = dict(status='complete', models=15, controls=12, fits=fits, rows=metrics_rows, summary=summaries,
        comparisons=pairs, conclusions=conclusions, no_training=True,
        limits=['Posthoc decoder intervention; cannot establish the cause of training-time deletion bias.',
                'One shared train1024 subset; no subset-bootstrap uncertainty for b.',
                'Dev/ESTR exposed; small ESTR and correlated experiments; no universal CTC law.'])
    save(OUT / 'blank-comparison.json', result); export('blank-metrics.csv', metrics_rows); export('blank-calibration.csv', fits)
    export('blank-paired.csv', [dict(dataset=p['dataset'], candidate=p['candidate'], control=p['control'],
        candidate_variant=p['candidate_variant'], control_variant=p['control_variant'], **r) for p in pairs for r in p['per_seed']])
    lines = ['# 步骤B：训练集1024图拟合的blank单常数校准', '',
        '15个模型（12个教师KD、3个无教师一致性），各自匹配对应无KD模型的训练子集“预测字符总数/GT字符总数”。只降低blank logit，b∈[0,10]，精确扫描所有贪心路径变化点，不假定解码长度单调。',
        '全部27个模型的训练集推理与15个b先完成并封存，随后才进行本轮Dev/ESTR评估；无开发或测试分数拟合。无KD基线固定b=0。', '',
        '| 数据 | 方法 | 原始词准% | 校准词准% | 原始CER% | 校准CER% | 原始删除 | 校准删除 |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for dataset in ['dev', 'estr']:
        for code in codes:
            a = next(r for r in summaries if (r['dataset'],r['code'],r['variant'])==(dataset,code,'raw'))
            b = next(r for r in summaries if (r['dataset'],r['code'],r['variant'])==(dataset,code,'calibrated'))
            lines.append(f"| {dataset} | {code} | {a['accuracy_mean']:.3f} | {b['accuracy_mean']:.3f} | {a['cer_mean']:.3f} | {b['cer_mean']:.3f} | {a['deletions_mean']:.1f} | {b['deletions_mean']:.1f} |")
    lines += ['', '## 相对各自无KD基线的判定', '']
    for r in conclusions:
        lines.append(f"- {r['dataset']} / {r['code']}：{r['label']}；CER改善{r['cer_improvement_vs_no_kd']:+.3f}pp，词准变化{r['word_gain_vs_no_kd']:+.3f}pp；删除相对原模型{r['deletion_change_vs_raw']:+.1f}，相对无KD{r['deletion_change_vs_no_kd']:+.1f}。")
    lines += ['', '## 解释限制', '',
        '降低blank直接改变解码行为。删除减少只能证明本干预改变了错误组成；必须同时看替换、插入、CER和词准，不能据此单独认定blank先验是训练失效根因。',
        '若训练集目标不可达或只能近似匹配，已在blank-calibration.csv记录，不扩大范围或改用Dev调参。',
        '失败只否定这项固定训练子集、单常数、单方向的校准；不能排除所有blank机制或所有蒸馏方式。即使达到数值门槛，也不自动启动新训练。',
        '原模型预测保留，ESTR60分数已暴露且样本小，不能借助ESTR选b或选算法。逐种子差值、替换/插入/删除、长度比、blank后验与区间见CSV/JSON。']
    (OUT / '步骤B-blank校准报告.md').write_text('\n'.join(lines)+'\n')
    return result


def main():
    protocol = guard()
    a, b = task_a(protocol), task_b(protocol)
    save(OUT / 'analysis-completed.json', dict(status='complete', test_checkpoints=23, calibrated_models=15,
        fixed_train_subset=1024, no_training=True, all_original_artifacts_preserved=True,
        historical_dev_exact=all(r['historical_raw_exact'] for r in b['rows'] if r['dataset']=='dev')))
    (OUT / '中文综合总结.md').write_text('# CTC 分布匹配与blank偏移：统一推理复核\n\n'
        '本轮仅推理：23个固定Last统一复核已暴露Test4373；15个分布匹配模型在固定train1024拟合b后，在Dev837/ESTR60评估。未训练、未调参、未覆盖历史文件。\n\n'
        f"步骤A预设复核判据：{'达到' if a['passes_fixed_test_review_rule'] else '未达到'}；不等于独立盲测或机制因果证明。\n\n"
        '步骤B按各课程与同种子无KD基线分别解释，详见步骤B报告；所有正负结果、b和不可达情况均保留。\n\n'
        '完整数据见test-comparison.json、blank-comparison.json与对应CSV。Reverse保留作无KD对照，不再扩展课程排列；本轮不自动触发任何新训练。\n')
    guard()


if __name__ == '__main__': main()
