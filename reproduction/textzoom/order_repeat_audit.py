"""CPU-only checks for repetitions; does not change the frozen training recipe."""
import hashlib,json,math
import numpy as np
import torch
from reproduction.textzoom.order_repeat import ROOT,OUT,RUN,guard,read,save,sha
from reproduction.textzoom.order_controls.train import code_for
from reproduction.textzoom.order_controls.quality import balanced_schedule
from reproduction.textzoom.aligned.components import official_components,optimizer_for,OfficialPairs
from reproduction.textzoom.staged_repeat_audit import predictions

def audit(course,seed):
    guard();code=code_for(course);folder=RUN/f'{code}-seed{seed}';cfg=read(folder/'config.json')
    pilot=read(RUN/f'{code}-seed42/config.json');expected=pilot|dict(seed=seed,output=str(folder))
    ids=[f"{s}/{r['index']:09d}" for s,r in OfficialPairs('train').items]
    assert hashlib.sha256('\n'.join(ids).encode()).hexdigest()==cfg['training_sample_ids_sha256']
    if course=='mixed':
        _,table=balanced_schedule(ids,seed)
        assert all(np.all((table==i).sum(1)==10) for i in range(3))
        expected['assignment_sha256']=hashlib.sha256(table.tobytes()).hexdigest()
    assert cfg==expected,'Config differs beyond seed/output and private per-seed mixed assignment'
    assert all(sha(ROOT/p)==h for p,h in cfg['source_sha256'].items())
    done=read(folder/'completed.json')
    assert done['global_step']==3900 and done['epochs']==30 and not done['smoke'] and done['teacher_unchanged'] is None
    assert done['primary_real_lr_samples']==495660 and done['supervised_views']==991320 and done['inference_parameters']==5128255
    assert done['primary_weighted_steps']==done['auxiliary_weighted_steps']==1950 and done['student_updated']
    rows=list(map(json.loads,(folder/'events.jsonl').read_text().splitlines()));ep=[r for r in rows if r['event']=='transfer_epoch'];val=[r for r in rows if r['event']=='validation'];tr=[r for r in rows if r['event']=='train']
    assert len(ep)==len(val)==30 and len(tr)==390 and [r['step'] for r in tr]==list(range(10,3901,10))
    assert all(r['kd_loss']==r['kd_coefficient']==0 for r in tr)
    ref=ROOT/f'reproduction/runs/textzoom-staged-aux/StageAux-S1-seed{seed}'
    refcfg=read(ref/'config.json')
    assert all(cfg[k]==refcfg[k] for k in ['student_initial_sha256','official_loss','official_optimizer','official_scheduler','effective_peak_lr','data_audit_sha256','mr_calibration_sha256'])
    oe=[r for r in map(json.loads,(ref/'events.jsonl').read_text().splitlines()) if r['event']=='transfer_epoch']
    assert [(r['sample_order_sha256'],r['augmented_input_sha256']) for r in ep]==[(r['sample_order_sha256'],r['augmented_input_sha256']) for r in oe]
    data=read(ROOT/'reproduction/results/textzoom/staged-aux-repeat/data-and-ctc-audit.json');assert data['ids_disjoint'] and data['raw_image_hashes_disjoint']
    assert data['data_sha256']==cfg['data_audit_sha256']
    bad={r['sample_id'] for r in data['infeasible']['train']}
    assert all(set(r['infeasible_ids'])==bad and r['samples']==r['primary_real_lr_samples']==16522 and r['primary_weight_sum']==r['auxiliary_weight_sum']==8261 for r in ep)
    totals={k:sum(r['auxiliary_domain_counts'][k] for r in ep) for k in ['HR','MR','LR']};assert totals==dict(HR=165220,MR=165220,LR=165220)
    if course=='reverse':
        assert [r['auxiliary_domain'] for r in ep]==['LR']*10+['MR']*10+['HR']*10
        assert all(r['auxiliary_input_sha256']==r['augmented_input_sha256'] for r in ep[:10])
        if seed==42:
            lv=[r for r in map(json.loads,(ROOT/'reproduction/runs/textzoom-domain/Domain-L-seed42/events.jsonl').read_text().splitlines()) if r['event']=='validation']
            assert [r['metrics'] for r in val[:10]]==[r['metrics'] for r in lv[:10]]
    model,_,_,modelcfg=official_components();optimizer,scheduler=optimizer_for(model,modelcfg,30,130);lrs={}
    for step in range(1,3901):optimizer.step();scheduler.step();lrs[step]=optimizer.param_groups[0]['lr']
    assert all(abs(r['lr']-lrs[r['step']])<1e-14 and math.isfinite(r['grad_norm']) and r['grad_norm']>0 for r in tr)
    last=torch.load(folder/'last.pth',map_location='cpu',weights_only=False);states=last['optimizer']['state']
    assert last['epoch']==30 and last['global_step']==3900 and last['config']==cfg and last['scheduler']['last_epoch']==3900
    assert len(states)==203 and all(float(v['step'])==3900 for v in states.values())
    assert all(torch.isfinite(v[k]).all() for v in states.values() for k in ['exp_avg','exp_avg_sq'])
    assert all(torch.isfinite(v).all() for v in last['state_dict'].values())
    initial=model.state_dict();assert last['state_dict'].keys()==initial.keys()
    changed=[n for n,p in model.named_parameters() if not torch.equal(initial[n],last['state_dict'][n])]
    assert all(any(n.startswith(prefix) for n in changed) for prefix in ['encoder.','decoder.ctc_decoder.','decoder.gtc_decoder.'])
    best_index=max(range(30),key=lambda i:val[i]['metrics']['accuracy']);best=torch.load(folder/'best.pth',map_location='cpu',weights_only=False)
    assert best['epoch']==best_index+1 and best['global_step']==val[best_index]['step'] and done['last']==val[-1]['metrics']
    dev={f"{s}/{r['index']:09d}":r for s,r in OfficialPairs('dev').items}
    pl=predictions(folder,'last',val[-1]['metrics'],dev);pb=predictions(folder,'best',val[best_index]['metrics'],dev)
    save(OUT/f'audit-{code}-seed{seed}.json',dict(status='passed',code=code,seed=seed,config_and_sources_unchanged=True,main_inputs_equal_same_seed_S1=True,optimizer_parameter_tensors=203,all_optimizer_steps_3900=True,encoder_ctc_sgm_updated=True,finite_positive_sampled_gradients=390,official_learning_rate_checked=True,no_kd_or_teacher=True,auxiliary_domain_exposures=totals,per_image_each_domain_10=True,data_audit_reused_sha256=sha(ROOT/'reproduction/results/textzoom/staged-aux-repeat/data-and-ctc-audit.json'),ctc_infeasible_train_ids=sorted(bad),last=pl,best=pb,best_epoch=best_index+1,checkpoint_sha256={k:sha(folder/(k+'.pth')) for k in ['last','best']},test_inference=False,limits='No no-KD double-LR trajectory exists for seeds43/44. Auxiliary LR augmented instances can differ by scheduling. Exact image/ID separation does not resolve pretraining/scene overlap.'))
    print('ORDER_REPEAT_AUDIT',code,seed,'passed',flush=True)

if __name__=='__main__':
    for seed in [42,43,44]:
        for course in ['reverse','mixed']:audit(course,seed)
