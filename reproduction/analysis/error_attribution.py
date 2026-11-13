"""Post-hoc paired error attribution, with alignment ambiguity made explicit."""
import csv
import gzip
import json
import statistics
from collections import Counter
from functools import lru_cache

import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.stats import spearmanr

from reproduction.analysis.error_attribution_probe import OUT, DEV, ESTR, SEEDS, folder, records
from reproduction.common import ROOT
from reproduction.textzoom.data import normalize
from reproduction.textzoom.e3_pilot import read, save, sha
from reproduction.textzoom.analyze_reliability import conditional_rank, eligible_mask

PAIRS = [('KD-Reverse-Base', 'Order-Reverse'), ('KD-Reverse-Tiny', 'Order-Reverse'),
         ('KD-HMH-Base', 'End-HMH'), ('KD-S1-Base', 'StageAux-S1'),
         ('KD-Reverse-Base', 'KD-Reverse-Tiny')]
KD = [a for a, b in PAIRS[:4]]


def mean(values):
    selected=[v for v in values if v is not None]
    return statistics.mean(selected) if selected else None


def write_csv(name, rows):
    if not rows:
        return
    with (OUT / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)


@lru_cache(None)
def edit_detail(gt, pred):
    # Track deletion extrema over every minimum-cost Levenshtein path.
    dp = [[None] * (len(pred) + 1) for _ in range(len(gt) + 1)]
    for i in range(len(gt) + 1):
        dp[i][0] = (i, i, i)
    for j in range(len(pred) + 1):
        dp[0][j] = (j, 0, 0)
    for i in range(1, len(gt) + 1):
        for j in range(1, len(pred) + 1):
            options = []
            for x, y, cost, deletion in [(i-1, j-1, int(gt[i-1] != pred[j-1]), 0),
                                          (i-1, j, 1, 1), (i, j-1, 1, 0)]:
                value, lo, hi = dp[x][y]
                options.append((value + cost, lo + deletion, hi + deletion))
            best = min(x[0] for x in options)
            dp[i][j] = (best, min(x[1] for x in options if x[0] == best), max(x[2] for x in options if x[0] == best))
    ops = Levenshtein.editops(gt, pred)
    counts = Counter(op.tag for op in ops)
    distance, lower, upper = dp[-1][-1]
    assert distance == len(ops) == Levenshtein.distance(gt, pred)
    assert lower <= counts['delete'] <= upper
    assert counts['delete'] - counts['insert'] == len(gt) - len(pred)
    deletions = []
    for op in ops:
        if op.tag == 'delete':
            pos = op.src_pos
            repeat = (pos > 0 and gt[pos-1] == gt[pos]) or (pos+1 < len(gt) and gt[pos+1] == gt[pos])
            deletions.append(dict(character=gt[pos], position='first' if pos == 0 else 'last' if pos == len(gt)-1 else 'middle', repeated=repeat))
    return dict(substitutions=counts['replace'], deletions=counts['delete'], insertions=counts['insert'],
                deletion_min=lower, deletion_max=upper, deletion_events=deletions)


def cases(dataset, code, seed):
    path = folder(code, seed) / 'last-dev-predictions.jsonl' if dataset == 'dev' else ESTR / f'{code}-seed{seed}-predictions.jsonl'
    result = {}
    for row in records(path):
        gt, pred = normalize(row['ground_truth']), normalize(row['prediction'])
        assert row['correct'] == (gt == pred) and row['edits'] == Levenshtein.distance(gt, pred)
        assert row['sample_id'] not in result
        result[row['sample_id']] = dict(row, gt=gt, pred=pred, gt_length=len(gt), pred_length=len(pred),
            length_ratio=len(pred) / len(gt) if gt else None,
            length_bin='0(symbol-only)' if not gt else '1-4' if len(gt) < 5 else '5-7' if len(gt) < 8 else '8+',
            repeated=any(a == b for a, b in zip(gt, gt[1:])), **edit_detail(gt, pred))
    assert len(result) == (837 if dataset == 'dev' else 60)
    return result


def probes(dataset, code, seed, view):
    path = OUT / f'{dataset}-{code}-seed{seed}-{view}.jsonl.gz'
    with gzip.open(path, 'rt') as f:
        return {row['sample_id']: row for row in map(json.loads, f)}


def delta_rows(a, b):
    assert a.keys() == b.keys() and all(a[k]['ground_truth'] == b[k]['ground_truth'] for k in a)
    keys = sorted(a)
    chars = sum(a[k]['gt_length'] for k in keys)
    gained = sum(a[k]['correct'] and not b[k]['correct'] for k in keys)
    lost = sum(b[k]['correct'] and not a[k]['correct'] for k in keys)
    row = dict(samples=len(keys), new_correct=gained, lost_correct=lost,
        word_gain_pp=100*(gained-lost)/len(keys),
        cer_improvement_pp=100*sum(b[k]['edits']-a[k]['edits'] for k in keys)/chars if chars else None,
        predicted_characters_delta=sum(a[k]['pred_length']-b[k]['pred_length'] for k in keys),
        length_ratio_delta=mean([a[k]['length_ratio']-b[k]['length_ratio'] for k in keys if a[k]['gt_length']]),
        baseline_wrong=sum(not b[k]['correct'] for k in keys), baseline_correct=sum(b[k]['correct'] for k in keys))
    for name in ['substitutions', 'deletions', 'insertions']:
        row[name + '_increase'] = sum(a[k][name]-b[k][name] for k in keys)
    row['deletion_increase_min_all_optimal_paths'] = sum(a[k]['deletion_min']-b[k]['deletion_max'] for k in keys)
    row['deletion_increase_max_all_optimal_paths'] = sum(a[k]['deletion_max']-b[k]['deletion_min'] for k in keys)
    row['rescue_rate'] = gained / row['baseline_wrong'] if row['baseline_wrong'] else None
    row['regression_rate'] = lost / row['baseline_correct'] if row['baseline_correct'] else None
    assert row['predicted_characters_delta'] == row['insertions_increase'] - row['deletions_increase']
    return row


def main():
    assert read(OUT / 'probe-completed.json')['status'] == 'complete'
    all_cases, all_probes, metrics, comparisons, strata, deletions, matrix, intersections = {}, {}, [], [], [], [], [], []
    blank_groups,character_contrasts=[],[]
    for dataset, summary in [('dev', read(DEV / 'comparison.json')['summary']['last']),
                              ('estr', read(ESTR / 'comparison.json')['summary'])]:
        codes = [r['code'] for r in summary]
        for code in codes:
            for seed in SEEDS:
                data = cases(dataset, code, seed)
                posterior = probes(dataset, code, seed, 'lr' if dataset == 'dev' else 'native')
                assert data.keys() == posterior.keys()
                assert all(data[k]['prediction'] == posterior[k]['prediction'] for k in data)
                all_cases[dataset, code, seed] = data
                all_probes[dataset, code, seed] = posterior
                row = dict(dataset=dataset, code=code, seed=seed, samples=len(data),
                    accuracy=100*mean([r['correct'] for r in data.values()]),
                    cer=100*sum(r['edits'] for r in data.values())/sum(r['gt_length'] for r in data.values()),
                    gt_characters=sum(r['gt_length'] for r in data.values()), predicted_characters=sum(r['pred_length'] for r in data.values()),
                    length_ratio_mean=mean([r['length_ratio'] for r in data.values()]),
                    normalized_empty_labels=sum(not r['gt'] for r in data.values()),
                    nonempty_word_accuracy=100*mean([r['correct'] for r in data.values() if r['gt']]),
                    strict_word_accuracy=100*mean([r['prediction']==r['ground_truth'] for r in data.values()]),
                    ambiguous_edit_decomposition=sum(r['deletion_min'] != r['deletion_max'] for r in data.values()))
                for key in ['substitutions', 'deletions', 'insertions', 'deletion_min', 'deletion_max']:
                    row[key] = sum(r[key] for r in data.values())
                for key in ['blank_mean', 'blank_argmax_fraction', 'frame_entropy']:
                    row[key] = mean([r[key] for r in posterior.values()])
                metrics.append(row)
                for sample_id, r in data.items():
                    for event in r['deletion_events']:
                        deletions.append(dict(dataset=dataset, code=code, seed=seed, sample_id=sample_id,
                            length_bin=r['length_bin'], **event))
        for candidate, control in PAIRS:
            for seed in SEEDS:
                a, b = all_cases[dataset, candidate, seed], all_cases[dataset, control, seed]
                pa, pb = all_probes[dataset, candidate, seed], all_probes[dataset, control, seed]
                row = dict(dataset=dataset, candidate=candidate, control=control, seed=seed, **delta_rows(a, b))
                row['blank_mean_delta'] = mean([pa[k]['blank_mean']-pb[k]['blank_mean'] for k in a])
                row['blank_argmax_delta'] = mean([pa[k]['blank_argmax_fraction']-pb[k]['blank_argmax_fraction'] for k in a])
                row['raw_prediction_characters_delta']=sum(len(a[k]['prediction'])-len(b[k]['prediction']) for k in a)
                assert all(pa[k]['time_steps'] == pb[k]['time_steps'] for k in a)
                comparisons.append(row)
                for transition in ['both_correct','corrected','regressed','both_wrong']:
                    def category(k):
                        return ('both_correct' if a[k]['correct'] and b[k]['correct'] else
                                'corrected' if a[k]['correct'] else 'regressed' if b[k]['correct'] else 'both_wrong')
                    take=[k for k in a if category(k)==transition]
                    if take:
                        blank_groups.append(dict(dataset=dataset,candidate=candidate,control=control,seed=seed,
                            transition=transition,samples=len(take),
                            blank_mean_delta=mean([pa[k]['blank_mean']-pb[k]['blank_mean'] for k in take]),
                            predicted_characters_delta=sum(a[k]['pred_length']-b[k]['pred_length'] for k in take)))
                if (candidate,control) in PAIRS[:4]:
                    count_a,count_b=Counter(),Counter()
                    for k in a:
                        for counter,r in [(count_a,a[k]),(count_b,b[k])]:
                            for event in r['deletion_events']:
                                for kind,value in [('character',event['character']),('position',event['position']),('repeated',str(event['repeated']))]:
                                    counter[kind,value]+=1
                    for kind,value in sorted(set(count_a)|set(count_b)):
                        if kind=='character':exposure=sum(r['gt'].count(value) for r in a.values())
                        elif kind=='position':exposure=sum(1 if value=='first' else int(r['gt_length']>1) if value=='last' else max(0,r['gt_length']-2) for r in a.values() if r['gt_length'])
                        else:exposure=None
                        character_contrasts.append(dict(dataset=dataset,candidate=candidate,control=control,seed=seed,
                            kind=kind,value=value,candidate_deletions=count_a[kind,value],control_deletions=count_b[kind,value],
                            deletion_increase=count_a[kind,value]-count_b[kind,value],gt_occurrences=exposure,
                            note='One optimal edit path; position/character attribution can be ambiguous.'))
                for length in ['0(symbol-only)', '1-4', '5-7', '8+']:
                    for errors in [0, 1, 2]:
                        take = [k for k in a if a[k]['length_bin'] == length and min(b[k]['edits'], 2) == errors]
                        if take:
                            strata.append(dict(dataset=dataset, candidate=candidate, control=control, seed=seed,
                                length_bin=length, baseline_edit_bin=str(errors) if errors < 2 else '2+',
                                **delta_rows({k:a[k] for k in take}, {k:b[k] for k in take})))
        for seed in SEEDS:
            reverse = all_cases[dataset, 'Order-Reverse', seed]
            gains, harms = {}, {}
            for code in KD:
                candidate = all_cases[dataset, code, seed]
                gains[code] = {k for k in reverse if candidate[k]['correct'] and not reverse[k]['correct']}
                harms[code] = {k for k in reverse if reverse[k]['correct'] and not candidate[k]['correct']}
            intersections.append(dict(dataset=dataset, seed=seed,
                gains={k:sorted(v) for k,v in gains.items()}, harms={k:sorted(v) for k,v in harms.items()},
                all_kd_corrected=sorted(set.intersection(*gains.values())),
                all_kd_harmed=sorted(set.intersection(*harms.values())),
                tiny_only_corrected=sorted(gains['KD-Reverse-Tiny']-set.union(*(gains[c] for c in KD if c != 'KD-Reverse-Tiny'))),
                oracle_union_correct=sum(any(all_cases[dataset,c,seed][k]['correct'] for c in codes) for k in reverse),
                note='Oracle union uses GT and is descriptive complementarity, not a deployable selector.'))
            for key in sorted(reverse):
                row = dict(dataset=dataset, seed=seed, sample_id=key, ground_truth=reverse[key]['ground_truth'],
                           gt_length=reverse[key]['gt_length'], repeated=reverse[key]['repeated'])
                for code in codes:
                    r = all_cases[dataset,code,seed][key]
                    for field in ['prediction', 'correct', 'edits', 'pred_length']:
                        row[code + '/' + field] = r[field]
                matrix.append(row)
    teacher_summary, teacher_groups, correlations = [], [], []
    for dataset in ['dev', 'estr']:
        teachers = {}
        for size in ['tiny', 'base']:
            for view in (['hr', 'lr'] if dataset == 'dev' else ['native']):
                p = probes(dataset, 'Teacher-'+size, None, view)
                teachers[size, view] = p
                values = list(p.values())
                correct = [normalize(r['prediction']) == normalize(r['ground_truth']) for r in values]
                wrong_high = sum(not c and r['confidence'] >= .9 for r,c in zip(values,correct))
                row = dict(dataset=dataset, size=size, view=view, samples=len(p), correct=sum(correct),
                    accuracy=100*mean(correct),
                    predicted_length_delta=sum(len(normalize(r['prediction']))-len(normalize(r['ground_truth'])) for r in values),
                    high_confidence_wrong=wrong_high,
                    mean_confidence=mean([r['confidence'] for r in values]),
                    wrong_mean_confidence=mean([r['confidence'] for r,c in zip(values,correct) if not c]))
                for key in ['blank_mean','blank_argmax_fraction','expected_collapsed_length','mc_mean_length','inverse_length_weighted_mean','mc_empty_fraction']:
                    row[key]=mean([r[key] for r in values])
                teacher_summary.append(row)
        view='hr' if dataset=='dev' else 'native'
        tiny,base=teachers['tiny',view],teachers['base',view]
        quadrants=Counter((normalize(tiny[k]['prediction'])==normalize(tiny[k]['ground_truth']),
                           normalize(base[k]['prediction'])==normalize(base[k]['ground_truth'])) for k in tiny)
        for (t,b),n in sorted(quadrants.items()):
            teacher_groups.append(dict(dataset=dataset,group='teacher_capacity_quadrant',tiny_correct=t,base_correct=b,samples=n))
        for candidate,control in PAIRS[:4]:
            teacher=teachers['tiny' if candidate.endswith('Tiny') else 'base',view]
            for seed in SEEDS:
                a,b=all_cases[dataset,candidate,seed],all_cases[dataset,control,seed]
                keys=sorted(a)
                for correct in [True,False]:
                    take=[k for k in keys if (normalize(teacher[k]['prediction'])==normalize(a[k]['ground_truth']))==correct]
                    if take:
                        teacher_groups.append(dict(dataset=dataset,group='teacher_correct_transfer',candidate=candidate,control=control,
                            seed=seed,teacher_correct=correct,**delta_rows({k:a[k] for k in take},{k:b[k] for k in take})))
                scores=[teacher[k]['confidence'] for k in keys]
                benefit=[b[k]['edits']-a[k]['edits'] for k in keys]
                rho=float(spearmanr(scores,benefit).statistic) if len(set(benefit))>1 else None
                groups=np.array([min(b[k]['edits'],2)*4+['0(symbol-only)','1-4','5-7','8+'].index(a[k]['length_bin']) for k in keys])
                eligible=eligible_mask(groups)
                adjusted=conditional_rank(np.array(scores),np.array(benefit),groups,eligible)
                correlations.append(dict(dataset=dataset,candidate=candidate,control=control,seed=seed,
                    confidence_benefit_rho=rho if rho is not None and np.isfinite(rho) else None,
                    within_stratum_rho=float(adjusted) if np.isfinite(adjusted) else None,
                    eligible_samples=int(eligible.sum()),
                    scope='Raw and fixed-stratum descriptive ranks; no confidence interval or causal claim'))
    consistent=[]
    for dataset in ['dev','estr']:
        subset=[r for r in intersections if r['dataset']==dataset]
        for code in KD:
            consistent.append(dict(dataset=dataset,code=code,
                corrected_all_three_seeds=sorted(set.intersection(*(set(r['gains'][code]) for r in subset))),
                harmed_all_three_seeds=sorted(set.intersection(*(set(r['harms'][code]) for r in subset)))))
    result=dict(status='complete',posthoc=True,no_training=True,checkpoint='fixed Last30',
        unique_dev_images=837,unique_estr_images=60,metrics=metrics,comparisons=comparisons,
        teacher_summary=teacher_summary,teacher_groups=teacher_groups,confidence_benefit=correlations,
        intersections=intersections,consistent_examples=consistent,blank_transition_groups=blank_groups,
        limits=['Same images across seeds are not independent observations.',
                'All results are post-hoc on exposed data; no algorithm selection or independent-generalization claim.',
                'Deletion character/position tables use one optimal path; deletion ranges enumerate all optimal paths.',
                'Endpoint blank associations cannot establish why training changed predictions.'])
    save(OUT/'attribution.json',result)
    for name,rows in [('model-metrics.csv',metrics),('paired-attribution.csv',comparisons),
                      ('difficulty-strata.csv',strata),('deletion-events.csv',deletions),
                      ('teacher-summary.csv',teacher_summary),('confidence-benefit.csv',correlations)]:
        write_csv(name,rows)
    write_csv('blank-transition-groups.csv',blank_groups)
    write_csv('deletion-character-contrasts.csv',character_contrasts)
    for dataset in ['dev','estr']:
        write_csv(dataset+'-cross-method-matrix.csv',[r for r in matrix if r['dataset']==dataset])
    with gzip.open(OUT/'per-image-evidence.jsonl.gz','wt') as f:
        for (dataset,code,seed),data in all_cases.items():
            for sample_id,row in data.items():
                f.write(json.dumps(dict(dataset=dataset,code=code,seed=seed,**row,posterior=all_probes[dataset,code,seed][sample_id]),ensure_ascii=False)+'\n')
    for p,expected in read(OUT/'probe-protocol.json')['protected'].items():
        assert sha(ROOT/p)==expected,p
    print(json.dumps(dict(comparisons=comparisons,teacher_summary=teacher_summary,consistent=consistent),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
