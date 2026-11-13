"""Cached blank topology and fixed-offset decoder sweeps; no model inference."""
import collections,json
import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.stats import spearmanr
from reproduction.analysis.causal_audit.common import ROOT,OUT,read,save,sha,export,protocol
from reproduction.analysis.blank_audit.infer import load_cache,decode,name
from reproduction.analysis.blank_audit.core import metrics
from reproduction.textzoom.data import normalize

OLD=ROOT/'reproduction/results/blank-audit-20261113'


def runs(mask):
    padded=np.pad(np.asarray(mask,dtype=int),(1,1));change=np.diff(padded)
    return list(zip(np.where(change==1)[0].tolist(),np.where(change==-1)[0].tolist()))


def features(case,chars):
    path=np.where(case['margin']>=0,0,case['nonblank']);blank=path==0;regions=runs(blank);t=len(path)
    raw=[]
    for time,token in enumerate(path):
        if token and (time==0 or path[time-1]!=token):raw.append([chars[int(token)],time,time+1])
        elif token:raw[-1][2]=time+1
    spans=[r for r in raw if len(normalize(r[0]))==1]
    pred=''.join(normalize(r[0]) for r in spans);gt=normalize(case['ground_truth'])
    ops=Levenshtein.editops(gt,pred);d=sum(op.tag=='delete' for op in ops)
    odds=case['odds'].astype(float);p=1/(1+np.exp(-np.clip(odds,-700,700)))
    lengths=[e-s for s,e in regions]
    row=dict(sample_id=case['sample_id'],ground_truth=case['ground_truth'],prediction=pred,time_steps=t,
        mean_blank=float(p.mean()),blank_argmax_fraction=float(blank.mean()),nonblank_mass=float(1-p.mean()),
        blank_run_count=len(lengths),longest_blank_run=max(lengths,default=0),
        longest_blank_fraction=max(lengths,default=0)/t,mean_blank_run=float(np.mean(lengths)) if lengths else 0.,
        nonblank_frames=int((~blank).sum()),raw_collapsed_characters=len(raw),normalized_predicted_characters=len(pred),
        repeated_frames_removed=int((~blank).sum())-len(raw),gt_characters=len(gt),
        length_ratio=len(pred)/len(gt) if gt else None,deletions=d,edits=len(ops),
        path=path.tolist(),blank_intervals=regions,character_spans=spans)
    deletion=[]
    for op in ops:
        if op.tag!='delete':continue
        j=op.dest_pos;left=spans[j-1][2] if j>0 else 0;right=spans[j][1] if j<len(spans) else t
        region=runs(blank[left:right]);longest=max((e-s for s,e in region),default=0)
        deletion.append(dict(sample_id=case['sample_id'],character=gt[op.src_pos],gt_position=op.src_pos,
            greedy_insertion_position=j,left_time=left,right_time=right,gap_width=right-left,
            blank_frames_in_gap=int(blank[left:right].sum()),longest_blank_in_gap=longest,
            interpretation='Greedy-neighbor gap proxy; not known GT-character frame location.'))
    return row,deletion


def main():
    p=protocol();old=read(OLD/'protocol.json');rows=[];scan=[];maps={};deletions=[];protected={}
    for item in old['controls']+old['task_b']:
        key=name(item)
        for dataset in ['dev','estr']:
            cache=OLD/'cache'/f'{dataset}-{key}.npz';protected[str(cache.relative_to(ROOT))]=sha(cache)
            cases,chars=load_cache(cache);maps[dataset,key]={}
            historical={r['sample_id']:r for r in map(json.loads,(OLD/dataset/f'{key}-raw-predictions.jsonl').read_text().splitlines())}
            for case in cases:
                value,detail=features(case,chars)
                assert value['prediction']==normalize(historical[value['sample_id']]['prediction'])
                assert value['deletions']==historical[value['sample_id']]['deletions']
                value.update(code=item['code'],seed=item['seed'],dataset=dataset)
                rows.append(value);maps[dataset,key][case['sample_id']]=value
                deletions.extend(dict(code=item['code'],seed=item['seed'],dataset=dataset,**d) for d in detail)
            for b in p['blank_scan']['b_values']:
                m=metrics(decode(cases,chars,b));scan.append(dict(dataset=dataset,code=item['code'],seed=item['seed'],b=b,**m))
    matched=[];topology=[]
    for item in old['task_b']:
        a=maps['dev',name(item)];b=maps['dev',f'{item["control"]}-seed{item["seed"]}']
        selected=[k for k in a if abs(a[k]['mean_blank']-b[k]['mean_blank'])<=.005]
        matched.append(dict(code=item['code'],seed=item['seed'],samples=len(selected),threshold=.005,
            deletion_change=sum(a[k]['deletions']-b[k]['deletions'] for k in selected),
            longest_blank_fraction_change=float(np.mean([a[k]['longest_blank_fraction']-b[k]['longest_blank_fraction'] for k in selected])) if selected else None,
            interpretation='Same images at fixed endpoints, restricted mean-blank difference; observational selection, no mediator intervention.'))
    for (dataset,key),data in maps.items():
        if dataset!='dev':continue
        values=list(data.values());y=np.array([r['deletions'] for r in values],float)
        z=np.array([[1,r['gt_characters'],r['time_steps']] for r in values],float)
        residual_y=y-z@np.linalg.lstsq(z,y,rcond=None)[0]
        for field in ['mean_blank','blank_argmax_fraction','longest_blank_fraction','mean_blank_run','repeated_frames_removed']:
            x=np.array([r[field] for r in values],float);residual=x-z@np.linalg.lstsq(z,x,rcond=None)[0]
            rho=float(spearmanr(x,y).statistic) if np.std(x)>1e-12 and np.std(y)>1e-12 else None
            adjusted=float(spearmanr(residual,residual_y).statistic) if np.std(residual)>1e-12 and np.std(residual_y)>1e-12 else None
            topology.append(dict(model=key,feature=field,spearman_deletions=rho,linear_GTlength_T_residual_spearman=adjusted,
                interpretation='Descriptive correlation; GT length and T adjustment does not remove all image difficulty, selection or training confounding.'))
    save('blank-topology.json',dict(status='complete',per_image=rows,matched_mean_blank=matched,correlations=topology,
        available=['greedy paths','blank posterior','nonblank total mass','run lengths','collapse statistics'],
        unavailable=['full95class soft distributions','GT-conditioned alignment posteriors','true GT-character frame locations'],
        limitations=['Deleted-character gap is a neighboring predicted-character proxy, not a localized ground-truth correspondence.',
            'Levenshtein decomposition can be nonunique; source hashes do not make endpoint associations causal.']))
    export('blank-counterfactual.csv',scan);export('blank-matched-means.csv',matched);export('blank-correlations.csv',topology);export('deletion-gap-proxies.csv',deletions)
    save('blank-counterfactual.json',dict(status='complete',grid=p['blank_scan']['b_values'],rows=scan,
        no_b_selected=True,no_test_scan=True,no_new_inference=True,cache_sha256=protected))
    export('blank-image-features.csv',[{k:v for k,v in r.items() if k not in ['path','blank_intervals','character_spans']} for r in rows])
    plot(scan,old)
    assert all(sha(ROOT/path)==digest for path,digest in protected.items())
    print('BLANK',len(rows),'image endpoints',len(scan),'fixed scan rows',flush=True)


def plot(scan,old):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=OUT/'figures';out.mkdir(exist_ok=True)
    codes=list(dict.fromkeys(r['code'] for r in old['task_b']))
    for dataset in ['dev','estr']:
        fig,axes=plt.subplots(2,3,figsize=(13,8),layout='constrained')
        for ax,metric in zip(axes.flat,['deletions','substitutions','insertions','cer','accuracy','predicted_characters']):
            for code in codes:
                values=[r for r in scan if r['dataset']==dataset and r['code']==code]
                xs=sorted(set(r['b'] for r in values));ys=[np.mean([r[metric] for r in values if r['b']==x]) for x in xs]
                ax.plot(xs,ys,marker='.',label=code)
            ax.set_xscale('symlog',linthresh=.5);ax.set(xlabel='Blank offset b (fixed grid)',title=metric);ax.grid(alpha=.2)
        fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.06),ncol=3,fontsize=8)
        fig.suptitle(f'{dataset}: descriptive decoder intervention, no best offset selected')
        for ext in ['pdf','png']:fig.savefig(out/f'blank-sweep-{dataset}.{ext}',bbox_inches='tight',dpi=180)
        plt.close(fig)


if __name__=='__main__':main()
