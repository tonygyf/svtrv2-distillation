"""Summarize completed, immutable diagnostic outputs; no inference or fitting."""
import collections
import json
import statistics
from pathlib import Path

from reproduction.analysis.causal_audit.common import ROOT, OUT, read, save, export


def grouped(rows, fields):
    result = collections.defaultdict(list)
    for row in rows:
        result[tuple(row.get(k) for k in fields)].append(row)
    return result


def main():
    gradients = read(OUT / 'gradient-results.json')['rows']
    parameter_rows = []
    for (code,), rows in grouped(gradients, ['code']).items():
        parameter_rows.append(dict(code=code, endpoint_draws=len(rows),
            ctc_conflicts=sum(r['kd_ctc_cosine'] < 0 for r in rows),
            supervised_conflicts=sum(r['kd_supervised_cosine'] < 0 for r in rows),
            ctc_cosine_mean=statistics.mean(r['kd_ctc_cosine'] for r in rows),
            ctc_cosine_min=min(r['kd_ctc_cosine'] for r in rows),
            ctc_cosine_max=max(r['kd_ctc_cosine'] for r in rows),
            kd_over_ctc_grad_norm_mean=statistics.mean(r['kd_grad_norm']/r['ctc_grad_norm'] for r in rows),
            note='Three fitted seeds times two stochastic draws; six draws are not six independent training runs.'))
    samples = [row for f in sorted((OUT/'gradient-jobs').glob('*.json')) for row in read(f)['samples']]
    strata = []
    for r in samples:
        r['difficulty'] = 'correct' if r['student_edits']==0 else 'one_edit' if r['student_edits']==1 else 'two_plus_edits'
        r['teacher_group'] = 'correct' if r['teacher_correct'] is True else 'wrong' if r['teacher_correct'] is False else 'not_applicable'
    for (code, difficulty, teacher), rows in grouped(samples, ['code','difficulty','teacher_group']).items():
        cos = [r['logit_cosine'] for r in rows if r['logit_cosine'] is not None]
        strata.append(dict(code=code,student_difficulty=difficulty,teacher_group=teacher,
            endpoint_observations=len(rows),unique_images=len({r['sample_id'] for r in rows}),
            logit_cosine_mean=statistics.mean(cos) if cos else None,
            negative_cosine_fraction=sum(x<0 for x in cos)/len(cos) if cos else None,
            kd_blank_gradient_mean=statistics.mean(r['kd_blank_grad_mean'] for r in rows),
            note='Difficulty uses current greedy edit count, not a latent cause. Per-image main-logit gradient, not per-image parameter gradient; repeated observations not independent.'))
    history=[]
    for f in sorted((ROOT/'reproduction/runs').rglob('events.jsonl')):
        if 'diagnostics' in f.parts or any('smoke' in s.lower() for s in f.parts):continue
        rows=[]
        for line in f.read_text().splitlines():
            r=json.loads(line)
            if (r.get('gradient_cosine_before') is not None and r.get('kd_grad_norm',0)>0
                    and r.get('kd_coefficient',1)>0):rows.append(r)
        if rows:
            history.append(dict(folder=str(f.parent.relative_to(ROOT)),logged_probes=len(rows),
                epochs=sorted({r['epoch'] for r in rows}),negative_probes=sum(r['gradient_cosine_before']<0 for r in rows),
                negative_fraction=sum(r['gradient_cosine_before']<0 for r in rows)/len(rows),
                mean_cosine=statistics.mean(r['gradient_cosine_before'] for r in rows),
                scope='Historical logged SUP/shared-gradient versus KD probes; not necessarily CTC-only, not all batches, different source protocols kept separate.'))
    topology=read(OUT/'blank-topology.json');blank=[];collapse=[]
    for (dataset,code),rows in grouped(topology['per_image'],['dataset','code']).items():
        by_seed=grouped(rows,['seed']);values=[]
        for (seed,),rr in by_seed.items():
            values.append(dict(seed=seed,blank_mean=statistics.mean(r['mean_blank'] for r in rr),
                blank_argmax=statistics.mean(r['blank_argmax_fraction'] for r in rr),
                longest_fraction=statistics.mean(r['longest_blank_fraction'] for r in rr),
                deletions=sum(r['deletions'] for r in rr),predicted=sum(r['normalized_predicted_characters'] for r in rr)))
        blank.append(dict(dataset=dataset,code=code,seeds=[v['seed'] for v in values],
            **{k:statistics.mean(v[k] for v in values) for k in ['blank_mean','blank_argmax','longest_fraction','deletions','predicted']}))
        for (seed,),rr in by_seed.items():
            assert all(r['raw_collapsed_characters']==r['nonblank_frames']-r['repeated_frames_removed'] for r in rr)
            collapse.append(dict(dataset=dataset,code=code,seed=seed,**{
                k:sum(r[k] for r in rr) for k in ['time_steps','nonblank_frames','repeated_frames_removed',
                    'raw_collapsed_characters','normalized_predicted_characters','deletions']}))
    export('gradient-summary.csv',parameter_rows);export('gradient-strata.csv',strata)
    export('gradient-history.csv',history);export('blank-summary.csv',blank)
    export('ctc-collapse-accounting.csv',collapse)
    save('diagnostic-summary.json',dict(parameter_gradients=parameter_rows,logit_gradient_strata=strata,
        historical_gradient_probes=history,blank=blank,collapse=collapse,
        limitation='No mediator-controlled training or longitudinal gradients reconstructed from Last. Historical probes only where actually recorded.'))
    print(json.dumps(dict(parameter_gradients=parameter_rows,history_runs=len(history),strata=len(strata)),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
