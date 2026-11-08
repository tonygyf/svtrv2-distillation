"""Read-only CPU audit of existing cross-quality experiments; never trains/evaluates a model."""
import ast,collections,csv,gzip,hashlib,json,math,statistics,time
from pathlib import Path
import numpy as np,torch
from rapidfuzz.distance import Levenshtein
from scipy.stats import binomtest,spearmanr
from reproduction.textzoom.aligned.components import official_components,optimizer_for
from reproduction.textzoom.data import normalize
from reproduction.textzoom.paired_comparison import intervals
from reproduction.textzoom.endpoint_suite import guard as historical_guard,folder_for
from reproduction.textzoom.audit_integrity import scan_data,history
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'reproduction/results/textzoom/comprehensive-audit-20261108'
CODES=['Aligned-E1','Domain-L','Domain-H','StageAux-S1','Order-Reverse','Order-Mixed','End-HMH','End-HLM','End-MLH','StageAux-S2']
NAMES={'Aligned-E1':'E1单LR','Domain-L':'双LR','Domain-H':'固定HR','StageAux-S1':'S1正向','Order-Reverse':'反向','Order-Mixed':'随机混合','End-HMH':'HMH','End-HLM':'HLM','End-MLH':'MLH','StageAux-S2':'S2辅助+KD'}
PAIRS=[('Order-Reverse',x) for x in ['Aligned-E1','Domain-L','Domain-H','StageAux-S1','Order-Mixed']]+[('StageAux-S1',x) for x in ['Domain-L','Domain-H','Order-Mixed']]+[('Order-Mixed',x) for x in ['Domain-L','Domain-H']]+[('End-HMH',x) for x in ['StageAux-S1','Order-Reverse','Domain-L','Aligned-E1']]+[('Domain-L','Aligned-E1'),('Domain-H','Domain-L'),('StageAux-S2','StageAux-S1'),('End-HLM','StageAux-S1'),('End-MLH','Order-Reverse')]
INPUTS={}

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def record(p):
    p=Path(p);key=str(p.relative_to(ROOT));h=digest(p)
    if key in INPUTS:assert INPUTS[key]['sha256']==h,'Historical input changed during audit: '+key
    else:INPUTS[key]=dict(sha256=h,bytes=p.stat().st_size)
    return h
def read(p):record(p);return json.loads(Path(p).read_text())
def save(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def export(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def slope(values):return float(np.polyfit(np.arange(len(values)),values,1)[0])

def curve_summary(validation,epochs):
    assert len(validation)==len(epochs)==30
    cer=np.array([100*r['metrics']['cer'] for r in validation]);acc=np.array([100*r['metrics']['accuracy'] for r in validation])
    ctc=np.array([r['ctc_loss'] for r in epochs]);sgm=np.array([r['sgm_loss'] for r in epochs])
    bw=int(np.argmax(acc));bc=int(np.argmin(cer));main=np.array([r['supervised_loss'] for r in epochs])
    return dict(best_word_epoch=bw+1,min_cer_epoch=bc+1,best_word_accuracy=float(acc[bw]),cer_at_best_word=float(cer[bw]),min_observed_cer=float(cer[bc]),last_accuracy=float(acc[-1]),last_cer=float(cer[-1]),best_word_minus_last_pp=float(acc[bw]-acc[-1]),last_minus_min_cer_pp=float(cer[-1]-cer[bc]),last5_cer_mean=float(cer[-5:].mean()),last5_cer_range=[float(cer[-5:].min()),float(cer[-5:].max())],last5_accuracy_mean=float(acc[-5:].mean()),late_cer_change_pp=float(cer[25:].mean()-cer[20:25].mean()),late_ctc_change=float(ctc[25:].mean()-ctc[20:25].mean()),late_sgm_change=float(sgm[25:].mean()-sgm[20:25].mean()),late_main_loss_change=float(main[25:].mean()-main[20:25].mean()),late_cer_slope_pp=slope(cer[20:]),training_ctc_slope=slope(ctc),late_cer_above_previous5=int((cer[25:]>cer[20:25].mean()).sum()),opposing_late_trends=bool(cer[25:].mean()>cer[20:25].mean() and ctc[25:].mean()<ctc[20:25].mean()),epochs={str(e):dict(accuracy=float(acc[e-1]),cer=float(cer[e-1]),ctc_loss=float(ctc[e-1]),sgm_loss=float(sgm[e-1])) for e in [10,20,30]},switches={str(e):dict(cer_jump_pp=float(cer[e]-cer[e-1]),next3_minus_previous3_pp=float(cer[e:e+3].mean()-cer[e-3:e].mean()),last3_of_new_phase_minus_first3_pp=float(cer[e+7:e+10].mean()-cer[e:e+3].mean())) for e in [10,20]})

def prediction_cases(folder,kind,expected,dev):
    p=folder/f'{kind}-dev-predictions.jsonl';record(p);rows=list(map(json.loads,p.read_text().splitlines()));cases={r['sample_id']:r for r in rows};assert len(rows)==len(cases)==837 and cases.keys()==dev.keys()
    for sid,r in cases.items():
        gt,pred=normalize(r['ground_truth']),normalize(r['prediction']);assert r['ground_truth']==dev[sid]['raw_label'] and r['view']=='lr'
        ops=Levenshtein.editops(gt,pred);counts=collections.Counter(o.tag for o in ops)
        assert r['edits']==len(ops) and r['correct']==(gt==pred) and len(pred)-len(gt)==counts['insert']-counts['delete']
        r=r.copy();r.update(normalized_gt=gt,normalized_prediction=pred,length=len(gt),length_bias=len(pred)-len(gt),repeat_gt=any(a==b for a,b in zip(gt,gt[1:])),edit_types={k:counts[k] for k in ['replace','delete','insert']});cases[sid]=r
    edits=sum(r['edits'] for r in cases.values());chars=sum(r['length'] for r in cases.values());correct=sum(r['correct'] for r in cases.values())
    assert chars==4303 and edits==expected['character_errors'] and abs(edits/chars-expected['cer'])<1e-12 and abs(correct/837-expected['accuracy'])<1e-12
    return cases,dict(samples=837,characters=chars,correct=correct,edits=edits,accuracy=100*correct/837,cer=100*edits/chars,edit_types={k:sum(r['edit_types'][k] for r in cases.values()) for k in ['replace','delete','insert']},short_predictions=sum(r['length_bias']<0 for r in cases.values()),length_bias_mean=statistics.mean(r['length_bias'] for r in cases.values()),abs_length_bias_mean=statistics.mean(abs(r['length_bias']) for r in cases.values()))

def audit_runs(dev):
    initial,_,_,modelcfg=official_components();initial_state=initial.state_dict();opt,scheduler=optimizer_for(initial,modelcfg,30,130);lrs={}
    from reproduction.textzoom.train import digest as model_digest
    actual_initial_digest=model_digest(initial)
    for step in range(1,3901):opt.step();scheduler.step();lrs[step]=opt.param_groups[0]['lr']
    allruns=[];cases={};curve_rows=[];missing=[];metrics=[];initial_digest=None;all_configs=[]
    for code in CODES:
        for seed in [42,43,44]:
            folder=folder_for(code,seed)
            if not (folder/'completed.json').exists():
                if code=='End-HMH':missing.append(dict(code=code,seed=seed,folder_exists=folder.exists(),best_present=(folder/'best.pth').exists(),last_present=(folder/'last.pth').exists()))
                continue
            cfg=read(folder/'config.json');done=read(folder/'completed.json');epath=folder/'events.jsonl';record(epath);events=list(map(json.loads,epath.read_text().splitlines()));val=[r for r in events if r['event']=='validation'];ep=[r for r in events if r['event']=='transfer_epoch'];tr=[r for r in events if r['event']=='train']
            assert len(val)==len(ep)==30 and len(tr)==390 and [r['step'] for r in tr]==list(range(10,3901,10))
            assert [r['step'] for r in val]==[130*e for e in range(1,31)] and all(r['metrics']['samples']==837 for r in val)
            assert done['epochs']==30 and done['global_step']==3900 and done['exposures']==495660 and not done['smoke']
            assert cfg['seed']==seed and cfg['epochs']==30 and cfg['batch_size']==128 and cfg['train_samples']==16522 and cfg['dev_samples']==837
            if initial_digest is None:initial_digest=cfg['student_initial_sha256']
            assert cfg['student_initial_sha256']==initial_digest==actual_initial_digest and cfg['official_loss']==modelcfg['Loss'] and cfg['official_optimizer']==modelcfg['Optimizer'] and cfg['official_scheduler']==modelcfg['LRScheduler']
            assert all(abs(r['lr']-lrs[r['step']])<1e-14 and math.isfinite(r['grad_norm']) and r['grad_norm']>0 for r in tr)
            assert all(record(ROOT/p)==h for p,h in cfg['source_sha256'].items());assert record(ROOT/'reproduction/results/textzoom/data-audit.json')==cfg['data_audit_sha256']
            bw=max(range(30),key=lambda i:val[i]['metrics']['accuracy']);checkpoints={};cr=curve_summary(val,ep)
            for kind,index in [('last',29),('best',bw)]:
                path=folder/(kind+'.pth');record(path);ck=torch.load(path,map_location='cpu',weights_only=False)
                assert ck['epoch']==index+1 and ck['global_step']==val[index]['step'] and ck['config']==cfg
                assert ck['best_dev_accuracy']==max(r['metrics']['accuracy'] for r in val[:index+1])
                states=ck['optimizer']['state'];assert len(states)==203 and all(float(s['step'])==val[index]['step'] for s in states.values())
                assert all(torch.isfinite(s[k]).all() for s in states.values() for k in ['exp_avg','exp_avg_sq']) and ck['scheduler']['last_epoch']==val[index]['step']
                assert ck['state_dict'].keys()==initial_state.keys() and all(torch.isfinite(t).all() for t in ck['state_dict'].values())
                changed=[n for n,p in initial.named_parameters() if not torch.equal(p,ck['state_dict'][n])]
                assert all(any(n.startswith(prefix) for n in changed) for prefix in ['encoder.','decoder.ctc_decoder.','decoder.gtc_decoder.'])
                cp,stat=prediction_cases(folder,kind,val[index]['metrics'],dev);cases[code,seed,kind]=cp;metrics.append(dict(code=code,seed=seed,kind=kind,epoch=index+1,accuracy=stat['accuracy'],cer=stat['cer'],samples=837,characters=4303))
                checkpoints[kind]=dict(epoch=index+1,step=ck['global_step'],state_keys=list(ck.keys()),optimizer_tensors=len(states),changed_parameter_tensors=len(changed),prediction_statistics=stat,sha256=INPUTS[str(path.relative_to(ROOT))]['sha256']);del ck
            assert done['last']==val[-1]['metrics'];bad={tuple(sorted(r['infeasible_ids'])) for r in ep};assert len(bad)==1
            views=1 if code=='Aligned-E1' else 2
            if code!='Aligned-E1':assert done['supervised_views']==991320
            iskd=code=='StageAux-S2';assert done['teacher_unchanged']==(True if iskd else None)
            assert all((r['kd_loss']>0 if iskd else r['kd_loss']==0) for r in tr)
            totals={k:0 for k in ['HR','MR','LR']}
            if code=='Domain-L':totals['LR']=495660
            elif code=='Domain-H':totals['HR']=495660
            elif code!='Aligned-E1':
                for k in totals:totals[k]=sum(r.get('auxiliary_domain_counts',{}).get(k,0) for r in ep)
                if not any(totals.values()):totals={k:sum(16522 for r in ep if r['auxiliary_domain']==k) for k in totals}
            reference=read(folder_for('StageAux-S1',seed)/'config.json');refrows=list(map(json.loads,(folder_for('StageAux-S1',seed)/'events.jsonl').read_text().splitlines()));refep=[r for r in refrows if r['event']=='transfer_epoch']
            assert [(r['sample_order_sha256'],r['augmented_input_sha256']) for r in ep]==[(r['sample_order_sha256'],r['augmented_input_sha256']) for r in refep]
            r=dict(code=code,name=NAMES[code],seed=seed,folder=str(folder.relative_to(ROOT)),curve=cr,checkpoints=checkpoints,auxiliary_exposures=totals,primary_lr_exposures=495660,supervised_views=views*495660,weights=[1.,0.] if views==1 else [.5,.5],configuration=cfg,ctc_infeasible_ids=list(next(iter(bad))),grad_norm_above_clip=sum(r['grad_norm']>5 for r in tr),source_and_checkpoint_checks_passed=True)
            allruns.append(r);all_configs.append(cfg)
            for e,v in zip(ep,val):curve_rows.append(dict(code=code,seed=seed,epoch=e['epoch'],word_accuracy=100*v['metrics']['accuracy'],cer=100*v['metrics']['cer'],ctc_loss=e['ctc_loss'],sgm_loss=e['sgm_loss'],main_loss=e['supervised_loss'],auxiliary_loss=e.get('auxiliary_supervised_loss'),auxiliary_domain=e.get('auxiliary_domain','HR' if code=='Domain-H' else 'LR' if code=='Domain-L' else 'none')))
            print('MODEL_AUDIT',code,seed,'passed',flush=True)
    save(OUT/'run-audit.json',dict(runs=allruns,missing_hmh=missing));export('epoch-curves.csv',curve_rows);export('epoch10-20-30.csv',[r for r in curve_rows if r['epoch'] in [10,20,30]]);export('metrics.csv',metrics)
    return allruns,cases,curve_rows,metrics,missing

def paired_analysis(cases):
    result=[];errors=[]
    for candidate,control in PAIRS:
        seeds=[s for s in [42,43,44] if (candidate,s,'last') in cases and (control,s,'last') in cases];edits=[];words=[];per=[];lengths=None
        for seed in seeds:
            a,b=cases[candidate,seed,'last'],cases[control,seed,'last'];keys=sorted(a);assert a.keys()==b.keys() and all(a[k]['ground_truth']==b[k]['ground_truth'] for k in keys)
            lengths=np.array([a[k]['length'] for k in keys]);de=np.array([b[k]['edits']-a[k]['edits'] for k in keys]);dw=np.array([int(a[k]['correct'])-int(b[k]['correct']) for k in keys]);edits.append(de);words.append(dw)
            nnew=int((dw==1).sum());nlost=int((dw==-1).sum());p=binomtest(nnew,nnew+nlost,.5).pvalue if nnew+nlost else 1.
            per.append(dict(seed=seed,word_gain_pp=float(100*dw.mean()),cer_improvement_pp=float(100*de.sum()/lengths.sum()),new_correct=nnew,lost_correct=nlost,edit_reduction=int(de.sum()),mcnemar_exact_p=float(p),edit_types={k:sum(b[s]['edit_types'][k]-a[s]['edit_types'][k] for s in keys) for k in ['replace','delete','insert']}))
            if candidate=='End-HMH':
                for sid in keys:
                    x,y=a[sid],b[sid]
                    if x['edits']!=y['edits'] or x['prediction']!=y['prediction']:errors.append(dict(control=control,seed=seed,sample_id=sid,truth=x['ground_truth'],hmh=x['prediction'],control_prediction=y['prediction'],hmh_edits=x['edits'],control_edits=y['edits'],edit_improvement=y['edits']-x['edits'],deletion_improvement=y['edit_types']['delete']-x['edit_types']['delete']))
        stats=intervals(np.array(edits),np.array(words),lengths,resamples=10000,seed=20261108)
        for metric,key in [('cer','cer_improvement_pp'),('word','word_gain_pp')]:stats[metric+'_paired_seed_sd_pp']=statistics.stdev(r[key] for r in per) if len(per)>1 else None
        result.append(dict(key=candidate+'/'+control,candidate=candidate,control=control,seeds=seeds,statistics=stats,per_seed=per))
    flat=[r for c in result for r in c['per_seed']];ordered=sorted(range(len(flat)),key=lambda i:flat[i]['mcnemar_exact_p']);running=0.
    for rank,i in enumerate(ordered):running=max(running,min(1.,(len(flat)-rank)*flat[i]['mcnemar_exact_p']));flat[i]['mcnemar_holm_p']=running
    save(OUT/'paired-statistics.json',dict(comparisons=result,mcnemar_family=len(flat),limits='Per-seed McNemar is conditional on each fitted pair; Holm only covers these audit contrasts, not the whole historical search. Crossed bootstrap resamples shared image IDs and seeds;3 seeds and no scene clusters limit inference.'))
    export('paired-differences.csv',[dict(comparison=c['key'],**{k:v for k,v in r.items() if k!='edit_types'},**{k+'_reduction':v for k,v in r['edit_types'].items()}) for c in result for r in c['per_seed']])
    export('hmh-changed-cases.csv',errors);return result

def error_groups(cases,dev):
    rows=[]
    for control in ['StageAux-S1','Order-Reverse','Domain-L']:
        a,b=cases['End-HMH',42,'last'],cases[control,42,'last']
        groups={'all':list(a)}
        for sid,r in a.items():
            labels=['length_'+('0' if not r['length'] else '1-4' if r['length']<=4 else '5-8' if r['length']<=8 else '9+'),'repeat_'+str(r['repeat_gt']),'source_'+dev[sid]['source'],'quality_'+dev[sid]['quality_group'],'slack_'+('0-4' if dev[sid]['ctc_slack']<=4 else '5-12' if dev[sid]['ctc_slack']<=12 else '13+')]
            for name in labels:groups.setdefault(name,[]).append(sid)
        for group,ids in groups.items():
            chars=sum(a[k]['length'] for k in ids);row=dict(control=control,group=group,samples=len(ids),characters=chars,word_gain_pp=100*sum(int(a[k]['correct'])-int(b[k]['correct']) for k in ids)/len(ids),cer_improvement_pp=100*sum(b[k]['edits']-a[k]['edits'] for k in ids)/max(1,chars))
            for method,data in [('hmh',a),('control',b)]:
                row.update({method+'_'+kind:sum(data[k]['edit_types'][kind] for k in ids) for kind in ['replace','delete','insert']});row[method+'_length_bias']=statistics.mean(data[k]['length_bias'] for k in ids);row[method+'_short_predictions']=sum(data[k]['length_bias']<0 for k in ids)
            rows.append(row)
    export('character-groups.csv',rows);save(OUT/'character-groups.json',dict(rows=rows,limits='Overlapping descriptive strata; quality bins are train-calibrated edge-energy proxies, not official TextZoom easy/medium/hard. Levenshtein paths may be nonunique. No saved student logits, posterior blank traces or alignment paths in the inspected checkpoints/predictions; no blank-causal claim.'))
    return rows

def normalization_sensitivity(cases):
    rows=[];empty_ids=None
    for (code,seed,kind),data in cases.items():
        empty=[k for k,r in data.items() if not r['length']];nonempty=[r for r in data.values() if r['length']]
        if empty_ids is None:empty_ids=sorted(empty)
        assert empty_ids==sorted(empty)
        rows.append(dict(code=code,seed=seed,kind=kind,all_samples=len(data),nonempty_gt_samples=len(nonempty),empty_gt_samples=len(empty),empty_gt_correct=sum(data[k]['correct'] for k in empty),normalized_accuracy=100*sum(r['correct'] for r in data.values())/len(data),nonempty_gt_accuracy=100*sum(r['correct'] for r in nonempty)/len(nonempty),strict_raw_accuracy=100*sum(r['prediction']==r['ground_truth'] for r in data.values())/len(data)))
    result=dict(empty_gt_ids=empty_ids,rows=rows,limits='Posthoc sensitivity only; retain original alphanumeric-normalized primary metrics and original split. Normalized empty string is not evidence of a CTC blank-only path.')
    save(OUT/'normalization-sensitivity.json',result);export('normalization-sensitivity.csv',rows);return result

def controlled_prefixes(runs):
    checks=[]
    def events(code,seed):
        p=folder_for(code,seed)/'events.jsonl';record(p);return list(map(json.loads,p.read_text().splitlines()))
    pairs=[('End-HMH','StageAux-S1',42,20),('End-HLM','StageAux-S1',42,10),('End-MLH','Order-MR',42,10)]+[('StageAux-S1','Domain-H',s,10) for s in [42,43,44]]+[('Order-Reverse','Domain-L',s,10) for s in [42,43,44]]
    for a,b,seed,n in pairs:
        x,y=events(a,seed),events(b,seed);vx=[r for r in x if r['event']=='validation'];vy=[r for r in y if r['event']=='validation'];tx=[r for r in x if r['event']=='train'];ty=[r for r in y if r['event']=='train'];ex=[r for r in x if r['event']=='transfer_epoch'];ey=[r for r in y if r['event']=='transfer_epoch']
        assert [r['metrics'] for r in vx[:n]]==[r['metrics'] for r in vy[:n]]
        keys=['ctc_loss','sgm_loss','supervised_loss','auxiliary_supervised_loss','kd_loss','kd_coefficient','grad_norm','lr']
        assert [[r[k] for k in keys] for r in tx[:13*n]]==[[r[k] for k in keys] for r in ty[:13*n]]
        if 'auxiliary_input_sha256' in ex[0] and 'auxiliary_input_sha256' in ey[0]:assert [r['auxiliary_input_sha256'] for r in ex[:n]]==[r['auxiliary_input_sha256'] for r in ey[:n]]
        checks.append(dict(candidate=a,control=b,seed=seed,prefix_epochs=n,validation_and_training_samples_exact=True))
    from reproduction.textzoom.order_controls.quality import balanced_schedule
    from reproduction.textzoom.aligned.components import OfficialPairs
    ids=[f"{s}/{r['index']:09d}" for s,r in OfficialPairs('train').items]
    for r in runs:
        if r['code']=='Order-Mixed':
            _,table=balanced_schedule(ids,r['seed']);assert hashlib.sha256(table.tobytes()).hexdigest()==r['configuration']['assignment_sha256']
            assert all(np.all((table==k).sum(1)==10) for k in range(3))
    def body(path):
        record(path);s=path.read_text();s=s[s.index("    if (out/'config.json').exists():"):];return ast.dump(ast.parse('def checked():\n'+s[:s.index("if __name__=='__main__':")]))
    assert body(ROOT/'reproduction/textzoom/order_controls/train.py')==body(ROOT/'reproduction/textzoom/endpoint_controls/train.py')
    result=dict(prefix_checks=checks,mixed_per_id_exposures_checked_seeds=[42,43,44],endpoint_optimization_AST_identical=True,limits='Exact logged prefix inputs/validation/sampled losses; no epoch20 parameter checkpoint exists, so do not claim an independently reloaded epoch20 state match.')
    save(OUT/'controlled-prefixes.json',result);return result

def legacy_retention():
    common=read(ROOT/'reproduction/results/tiny-official-common.json');extended=read(ROOT/'reproduction/results/tiny-official-extended.json');legacy=read(ROOT/'reproduction/results/textzoom/E1-lrft-standard-last.json')
    assert common['checkpoint_sha256']==extended['checkpoint_sha256']==record(ROOT/'weights/tiny/best.pth')
    assert legacy['checkpoint_sha256']==record(ROOT/'reproduction/runs/textzoom/E1-lrft/last.pth')
    a={r['dataset']:r for r in common['rows']+extended['rows'] if r['condition']=='clean'};b={r['dataset']:r for r in legacy['rows'] if r['condition']=='clean'};assert a.keys()==b.keys()
    rows=[]
    for group,prefix in [('Common6','evaluation/'),('Union14M7','u14m/'),('OST2','OST/')]:
        keys=[k for k in a if k.startswith(prefix)];before=100*statistics.mean(a[k]['accuracy'] for k in keys);after=100*statistics.mean(b[k]['accuracy'] for k in keys)
        rows.append(dict(group=group,datasets=len(keys),pretrained_accuracy=before,legacy_e1_accuracy=after,change_pp=after-before))
    result=dict(rows=rows,scope='Original-Tiny vs oldCTC-only E1 final retention reports, same official MSR evaluation. Not currentHMH/SGM models, not a temporal overfitting test and not a fresh blind test.')
    save(OUT/'historical-retention.json',result);return result

def main():
    OUT.mkdir(parents=True,exist_ok=True);start=time.time();historical_guard()
    save(OUT/'scope.json',dict(no_training=True,no_new_model_inference=True,no_gpu=True,no_test_model_selection=True,primary='read original inputs, preserve historical artifacts',audit_code_version='v1',started=start))
    for p in [ROOT/'weights/tiny/best.pth',ROOT/'weights/tiny/config.yml',ROOT/'reproduction/textzoom/aligned/components.py',ROOT/'reproduction/textzoom/data.py',ROOT/'reproduction/textzoom/paired_comparison.py']:record(p)
    dev,data=scan_data(ROOT,OUT,read,record,save);hist=history(ROOT,OUT,read,record,save)
    runs,cases,curves,metrics,missing=audit_runs(dev);paired=paired_analysis(cases);groups=error_groups(cases,dev);normalization=normalization_sensitivity(cases);prefix=controlled_prefixes(runs);retention=legacy_retention()
    save(OUT/'audit-data.json',dict(data=data,history={k:v for k,v in hist.items() if k not in ['runs','test_rows']},runs=runs,metrics=metrics,paired=paired,missing_hmh=missing,character_groups=groups,normalization=normalization,controlled_prefixes=prefix,historical_retention=retention,scope='Existing-file audit only; no training, inference, data split change or checkpoint selection'))
    from reproduction.textzoom.report_comprehensive import report
    report(ROOT,OUT,runs,curves,metrics,paired,groups,data,hist,missing,normalization)
    historical_guard()
    for key,row in INPUTS.items():assert digest(ROOT/key)==row['sha256'],'Input mutated during audit: '+key
    save(OUT/'evidence-manifest.json',dict(files=INPUTS,all_rechecked_unchanged=True,seconds=time.time()-start))
    save(OUT/'verification.json',dict(status='passed',audited_runs=len(runs),audited_checkpoints=2*len(runs),raw_prediction_files=2*len(runs),all_historical_inputs_unchanged=True,no_training=True,no_inference=True,no_gpu=True,hmh_missing=missing,report_sha256=digest(OUT/'中文综合审计报告.md')))
    print('COMPREHENSIVE_AUDIT_COMPLETE',len(runs),'runs',len(INPUTS),'protected inputs',flush=True)
if __name__=='__main__':main()
