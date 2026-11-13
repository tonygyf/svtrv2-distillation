"""Audit nuisance variables before interpreting fixed-Last contrasts."""
import collections,json,functools
from pathlib import Path
import numpy as np
from reproduction.analysis.causal_audit.common import ROOT,OUT,read,save,export,sha,protocol
from reproduction.textzoom.paired_comparison import intervals
from reproduction.analysis.blank_audit.core import score

RUNS=ROOT/'reproduction/runs'
REG=[]
REPORTS=collections.defaultdict(list)


def configure():
    for p in RUNS.rglob('config.json'):
        c=read(p);d=read(p.parent/'completed.json')
        if c.get('smoke_steps') or d.get('smoke') or 'diagnostics' in p.parts:continue
        REG.append(dict(path=p.parent,cfg=c,done=d,seed=c['seed'],code=c.get('method',c.get('name',p.parent.name)),family=p.relative_to(RUNS).parts[0]))
    for p in (ROOT/'reproduction/results/textzoom').rglob('*.json'):
        if p.stat().st_size>2000000:continue
        try:r=read(p)
        except (ValueError,UnicodeError):continue
        if isinstance(r,dict) and isinstance(r.get('checkpoint'),str) and r.get('predictions_glob'):
            cp=Path(r['checkpoint'].replace('/workspace',str(ROOT)))
            if cp.name=='last.pth' and any('dev' in str(row.get('dataset','')) for row in r.get('rows',[])):
                paths=list(p.parent.glob(r['predictions_glob']))
                if paths:REPORTS[cp.parent].append(paths)


@functools.lru_cache(None)
def cases(path):
    direct=path/'last-dev-predictions.jsonl'
    sources=[direct] if direct.exists() else (REPORTS[path][0] if REPORTS[path] else [])
    if not sources:return None
    result={}
    for p in sources:
        for r in map(json.loads,p.read_text().splitlines()):
            if r.get('view','lr').lower()!='lr':continue
            s=score(r['sample_id'],r['ground_truth'],r['prediction']);result[s['sample_id']]=s
    if len(result)!=837:return None
    return result


@functools.lru_cache(None)
def events(path):return [json.loads(x) for x in (path/'events.jsonl').read_text().splitlines()] if (path/'events.jsonl').exists() else []


def find(code,seed,family=None):
    found=[r for r in REG if r['code']==code and r['seed']==seed and (family is None or r['family']==family)]
    if len(found)==1:return found[0]
    return None


def reference(seed,aligned=True):
    if aligned:return find('Aligned-E1',seed,'textzoom-aligned') or find('DPDefault-E1',seed)
    return next((r for r in REG if r['seed']==seed and r['path'].name in ['E1-lrft',f'E1-seed{seed}'] and
                r['family'] in ['textzoom','textzoom-followup','textzoom-fd-five']),None)


def views(run):
    c=run['cfg'];code=run['code']
    if code.startswith('Aligned-') or c.get('auxiliary')=='none':return 1
    if any(code.startswith(x) for x in ['Domain-','StageAux-','Order-','End-','KD-','Norm-','Moment-','Consistency-','Select-','AQ-','DPDefault-Dual','DPZero-Dual']):return 2
    if 'DP' in code and '-E1' in code:return 1
    return None


def checks(a,b):
    ca,cb=a['cfg'],b['cfg'];ea,eb=events(a['path']),events(b['path'])
    def eq(key,default=None):
        va,vb=ca.get(key,default),cb.get(key,default)
        return 'unknown' if va is None or vb is None else 'equal' if va==vb else 'different'
    def hashes(key):
        xa=[r[key] for r in ea if r.get('event')=='transfer_epoch' and key in r]
        xb=[r[key] for r in eb if r.get('event')=='transfer_epoch' and key in r]
        return 'unknown' if not xa or not xb else 'equal' if xa==xb else 'different'
    lr_a=[r['lr'] for r in ea if r.get('event')=='train'];lr_b=[r['lr'] for r in eb if r.get('event')=='train']
    return dict(initial_weights=eq('student_initial_sha256'),seed=eq('seed'),sample_order=hashes('sample_order_sha256'),
        augmentation_inputs=hashes('augmented_input_sha256'),
        msr_sgm='equal' if ('official_loss' in ca)==('official_loss' in cb) and ca.get('official_loss')==cb.get('official_loss') and ca.get('input_protocol')==cb.get('input_protocol') else 'different',
        batch_size=eq('batch_size'),optimizer=eq('official_optimizer') if 'official_optimizer' in ca else 'unknown',
        learning_rate='equal' if lr_a and lr_a==lr_b else 'different' if lr_a and lr_b else 'unknown',
        drop_path='different' if a['code'].startswith('DPZero')!=b['code'].startswith('DPZero') else 'equal',
        bn_forward_updates='unknown' if views(a) is None or views(b) is None else 'equal' if views(a)==views(b) else 'different',
        teacher=dict(candidate=ca.get('teacher_initial_sha256',ca.get('teacher_state_sha256')),
                     control=cb.get('teacher_initial_sha256',cb.get('teacher_state_sha256')),
                     candidate_frozen=a['done'].get('teacher_unchanged'),control_frozen=b['done'].get('teacher_unchanged')),
        epochs='equal' if a['done'].get('epochs')==b['done'].get('epochs') else 'different',
        last_budget='equal' if a['done'].get('global_step')==b['done'].get('global_step') else 'different')


def contrasts():
    rows=[]
    def add(label,a,b,factor):
        if a and b and a['path']!=b['path']:rows.append((label,a,b,factor))
    for r in REG:
        c,s,f=r['code'],r['seed'],r['family'];aligned='official_loss' in r['cfg'];base=reference(s,aligned)
        if aligned:
            target=None;factor='KD objective/controller'
            if f=='textzoom-aligned' and c!='Aligned-E1':target=base
            elif f=='textzoom-domain':
                cfg=r['cfg'];target=find('Domain-'+('A' if cfg.get('augment') else '')+{'none':'','lr':'L','hr':'H'}[cfg['auxiliary']],s) if cfg.get('kd') else base
                factor='KD added' if cfg.get('kd') else 'auxiliary/augmentation system (compound)'
            elif c in ['StageAux-S1','StageAux-S2']:
                target=find('StageAux-S1',s) if c.endswith('S2') else find('Domain-H',s);factor='KD added' if c.endswith('S2') else 'auxiliary quality schedule'
            elif c.startswith('Order-') or c.startswith('End-'):target=find('StageAux-S1',s);factor='auxiliary quality schedule/exposure'
            elif c.startswith('KD-'):
                control='Order-Reverse' if 'Reverse' in c else 'End-HMH' if 'HMH' in c else 'StageAux-S1';target=find(control,s);factor='KD added'
            elif c.startswith(('Norm-','Moment-','Select-')):target=find('KD-Reverse-Base',s);factor='KD normalization/moment/target filtering'
            elif c.startswith('Consistency-'):target=find('Domain-L',s);factor='same-image framewise consistency'
            elif c.startswith('DP'):
                if 'DualLR' in c:target=find(c.replace('DualLR','E1'),s) if c.startswith('DPZero') else base;factor='duplicate stochastic forward and BN updates (compound)'
                elif c.startswith('DPZero-E1'):target=base;factor='DropPath disabled'
            elif c.startswith('AQ-'):target=find('AQ-Shuffle',s) if c=='AQ-Rank' else find('Order-Mixed',s);factor='quality assignment'
            add(c+'/'+(target['code'] if target else '?'),r,target,factor)
        else:
            if c in ['E1-lrft','E1'] or r['path'].name.startswith('T-'):continue
            target=next((x for x in REG if x['family']==f and x['seed']==s and x['code'] in ['APCRD-E1','GR-Geometry','C-Sup']),None) or base
            add('legacy:'+c+'/'+(target['code'] if target else '?'),r,target,'legacy objective or training system')
    for s in [42,43,44]:
        add('Teacher capacity: Base/Tiny',find('KD-Reverse-Base',s),find('KD-Reverse-Tiny',s),'teacher capacity')
        add('E1/Base KD',find('Aligned-E3B-BaseT',s),reference(s),'KD added')
    for s in [42,43,44,123,2024]:
        a=find('DPZero-DualLR',s);b=find('DPDefault-DualLR',s) or find('Domain-L',s)
        add('DropPath zero/default Dual',a,b,'DropPath disabled')
        add('Default Dual/E1',b,reference(s),'duplicate stochastic forward and BN updates (compound)')
    seen=set();result=[]
    for label,a,b,factor in rows:
        key=(a['path'],b['path'])
        if key not in seen:seen.add(key);result.append((label,a,b,factor))
    return result


def main():
    protocol();configure();pair_rows=[];detail=[];unavailable=[];grouped=collections.defaultdict(list)
    sources=read(ROOT/'reproduction/results/paper-evidence-20261114/source-commit-links.json')
    traced={r['folder']:bool(r['compatible_commits']) for r in sources}
    for label,a,b,factor in contrasts():
        checks_=checks(a,b);aa,bb=cases(a['path']),cases(b['path'])
        if aa is None or bb is None:unavailable.append(dict(label=label,candidate=str(a['path'].relative_to(ROOT)),control=str(b['path'].relative_to(ROOT)),reason='No complete compatible837LR Last prediction set located'));continue
        assert aa.keys()==bb.keys();keys=sorted(aa);assert all(aa[k]['ground_truth']==bb[k]['ground_truth'] for k in keys)
        lengths=np.array([aa[k]['characters'] for k in keys]);e=np.array([bb[k]['edits']-aa[k]['edits'] for k in keys]);w=np.array([int(aa[k]['correct'])-int(bb[k]['correct']) for k in keys])
        unknown=[k for k,v in checks_.items() if v=='unknown'];different=[k for k,v in checks_.items() if v=='different']
        modern=traced.get(str(a['path'].relative_to(ROOT)),False) and traced.get(str(b['path'].relative_to(ROOT)),False)
        common_verified=not unknown and all(checks_[k]=='equal' for k in ['initial_weights','seed','sample_order','augmentation_inputs','msr_sgm','batch_size','optimizer','learning_rate','epochs','last_budget'])
        grade='A: nuisance audit verified; causal scope limited to specified treatment system' if modern and common_verified else 'B: partial/legacy evidence; not strict causal confirmation'
        if 'compound' in factor:grade+='; forward/BN/exposure bundled'
        pair=dict(label=label,candidate=a['code'],control=b['code'],seed=a['seed'],factor=factor,
            candidate_folder=str(a['path'].relative_to(ROOT)),control_folder=str(b['path'].relative_to(ROOT)),grade=grade,
            word_gain_pp=100*float(w.mean()),cer_improvement_pp=100*float(e.sum())/int(lengths.sum()),
            **{k+'_change':sum(aa[x][k]-bb[x][k] for x in keys) for k in ['deletions','substitutions','insertions','predicted_characters']},
            unknown_checks='|'.join(unknown),different_checks='|'.join(different))
        pair_rows.append(pair);detail.append(dict(**pair,checks=checks_));grouped[(a['code'],b['code'],a['family'],b['family'])].append((a['seed'],e,w,lengths))
    stats=[]
    for (a,b,fa,fb),parts in grouped.items():
        parts.sort(key=lambda x:x[0]);assert len({x[0] for x in parts})==len(parts)
        s=intervals(np.array([r[1] for r in parts]),np.array([r[2] for r in parts]),parts[0][3],resamples=10000)
        stats.append(dict(candidate=a,control=b,candidate_family=fa,control_family=fb,seeds=[r[0] for r in parts],statistics=s))
    # The first three default seeds reuse older folders/code names. Do not split
    # the registered five-seed factorial analysis by incidental folder aliases.
    factorial=[];interaction=[]
    for seed in [42,43,44,123,2024]:
        e1=reference(seed);dual=find('DPDefault-DualLR',seed) or find('Domain-L',seed)
        z1=find('DPZero-E1',seed);z2=find('DPZero-DualLR',seed)
        if not all([e1,dual,z1,z2]):continue
        aa,bb,cc,dd=[cases(r['path']) for r in [e1,dual,z1,z2]]
        if any(x is None for x in [aa,bb,cc,dd]):continue
        keys=sorted(aa);lengths=np.array([aa[k]['characters'] for k in keys])
        ed=np.array([aa[k]['edits']-bb[k]['edits'] for k in keys]);wd=np.array([int(bb[k]['correct'])-int(aa[k]['correct']) for k in keys])
        ez=np.array([cc[k]['edits']-dd[k]['edits'] for k in keys]);wz=np.array([int(dd[k]['correct'])-int(cc[k]['correct']) for k in keys])
        factorial.append((seed,ed,wd,lengths));interaction.append((seed,ed-ez,wd-wz,lengths))
    for code,parts in [('registered Default Dual/E1 five-seed',factorial),('registered DropPath difference-in-differences',interaction)]:
        if parts:
            s=intervals(np.array([r[1] for r in parts]),np.array([r[2] for r in parts]),parts[0][3],resamples=10000)
            stats.append(dict(candidate=code,control='registered factorial reference',candidate_family='canonical aliases',control_family='canonical aliases',seeds=[r[0] for r in parts],statistics=s))
    save('paired-database.json',dict(status='complete',formal_runs_scanned=len(REG),pairs=detail,groups=stats,unavailable=unavailable,
        interpretation='A is a measured-nuisance qualification, not guaranteed deterministic computation or mediator causation. No missing source hashes, hashes or runtime commits invented.'))
    export('paired-differences.csv',pair_rows)
    save('paired-unavailable.json',unavailable)
    print('PAIRS',len(pair_rows),'GROUPS',len(stats),'UNAVAILABLE',len(unavailable),flush=True)


if __name__=='__main__':main()
