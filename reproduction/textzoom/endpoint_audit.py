"""Read-only audits for terminal-quality interventions and double-LR repeats."""
import json,math
import torch
from reproduction.textzoom.endpoint_suite import ROOT,OUT,JOBS,folder_for,guard,read,save,sha
from reproduction.textzoom.endpoint_controls.quality import COURSES
from reproduction.textzoom.aligned.components import official_components,optimizer_for,OfficialPairs
from reproduction.textzoom.staged_repeat_audit import predictions

def events(folder):return list(map(json.loads,(folder/'events.jsonl').read_text().splitlines()))

def audit(code,seed,course):
    guard();folder=folder_for(code,seed);cfg=read(folder/'config.json');done=read(folder/'completed.json')
    if course is None:
        pilot=read(folder_for('Domain-L',42)/'config.json');assert cfg==pilot|dict(seed=seed,output=str(folder))
    else:
        expected=read(folder_for('Order-Reverse',42)/'config.json')|dict(course=course,output=str(folder),method=code,auxiliary_course=course,exposure_contract='HLM/MLH: HR10/MR10/LR10; HMH: HR20/MR10/LR0 auxiliary; main real LR30')
        paths=set(expected['source_sha256'])|{str(p.relative_to(ROOT)) for p in (ROOT/'reproduction/textzoom/endpoint_controls').glob('*.py')}
        expected['source_sha256']={p:sha(ROOT/p) for p in paths};assert cfg==expected,'Endpoint config changed beyond declared course and source adapter'
    assert all(sha(ROOT/p)==h for p,h in cfg['source_sha256'].items())
    assert done['global_step']==3900 and done['epochs']==30 and done['exposures']==495660 and done['supervised_views']==991320
    assert done['inference_parameters']==5128255 and done['student_updated'] and done['teacher_unchanged'] is None and not done['smoke']
    rows=events(folder);ep=[r for r in rows if r['event']=='transfer_epoch'];val=[r for r in rows if r['event']=='validation'];tr=[r for r in rows if r['event']=='train']
    assert len(ep)==len(val)==30 and len(tr)==390 and [r['step'] for r in tr]==list(range(10,3901,10))
    assert all(r['kd_loss']==r['kd_coefficient']==0 and math.isfinite(r['grad_norm']) and r['grad_norm']>0 for r in tr)
    reference=folder_for('StageAux-S1',seed);refcfg=read(reference/'config.json');re=[r for r in events(reference) if r['event']=='transfer_epoch']
    keys=['student_initial_sha256','epochs','batch_size','train_samples','dev_samples','official_loss','official_optimizer','official_scheduler','effective_peak_lr','data_audit_sha256']
    assert all(cfg[k]==refcfg[k] for k in keys)
    assert [(r['sample_order_sha256'],r['augmented_input_sha256']) for r in ep]==[(r['sample_order_sha256'],r['augmented_input_sha256']) for r in re]
    data=read(ROOT/'reproduction/results/textzoom/staged-aux-repeat/data-and-ctc-audit.json');bad={r['sample_id'] for r in data['infeasible']['train']}
    assert data['ids_disjoint'] and data['raw_image_hashes_disjoint'] and data['data_sha256']==cfg['data_audit_sha256']
    assert all(set(r['infeasible_ids'])==bad and r['samples']==16522 and r['supervised_views']==33044 for r in ep)
    if course:
        assert cfg['mr_calibration_sha256']==refcfg['mr_calibration_sha256'] and cfg['mr_fraction']==.1875
        assert [r['auxiliary_domain'] for r in ep]==[d for d in COURSES[course] for _ in range(10)]
        counts={k:sum(r['auxiliary_domain_counts'][k] for r in ep) for k in ['HR','MR','LR']}
        assert counts=={k:165220*COURSES[course].count(k) for k in counts}
        assert all(r['primary_weight_sum']==r['auxiliary_weight_sum']==8261 and r['primary_real_lr_samples']==16522 for r in ep)
        assert done['primary_weighted_steps']==done['auxiliary_weighted_steps']==1950
    else:counts=dict(HR=0,MR=0,LR=495660)
    prefix_code,prefix_epochs=('StageAux-S1',20) if code=='End-HMH' else ('StageAux-S1',10) if code=='End-HLM' else ('Order-MR',10) if code=='End-MLH' else ('Order-Reverse',10)
    old=events(folder_for(prefix_code,seed));ov=[r for r in old if r['event']=='validation'];ot=[r for r in old if r['event']=='train']
    assert [r['metrics'] for r in val[:prefix_epochs]]==[r['metrics'] for r in ov[:prefix_epochs]]
    if course:
        old_epochs=[r for r in old if r['event']=='transfer_epoch']
        assert [r['auxiliary_input_sha256'] for r in ep[:prefix_epochs]]==[r['auxiliary_input_sha256'] for r in old_epochs[:prefix_epochs]]
    numeric=['step','ctc_loss','sgm_loss','supervised_loss','auxiliary_supervised_loss','kd_loss','kd_coefficient','grad_norm','lr']
    assert [[r[k] for k in numeric] for r in tr[:13*prefix_epochs]]==[[r[k] for k in numeric] for r in ot[:13*prefix_epochs]]
    model,_,_,modelcfg=official_components();optimizer,scheduler=optimizer_for(model,modelcfg,30,130);lrs={}
    for step in range(1,3901):optimizer.step();scheduler.step();lrs[step]=optimizer.param_groups[0]['lr']
    assert all(abs(r['lr']-lrs[r['step']])<1e-14 for r in tr)
    last=torch.load(folder/'last.pth',map_location='cpu',weights_only=False);states=last['optimizer']['state']
    assert last['epoch']==30 and last['global_step']==3900 and last['config']==cfg and last['scheduler']['last_epoch']==3900
    assert len(states)==203 and all(float(v['step'])==3900 for v in states.values())
    assert all(torch.isfinite(v[k]).all() for v in states.values() for k in ['exp_avg','exp_avg_sq'])
    assert last['state_dict'].keys()==model.state_dict().keys() and all(torch.isfinite(v).all() for v in last['state_dict'].values())
    changed=[n for n,p in model.named_parameters() if not torch.equal(p,last['state_dict'][n])]
    assert all(any(n.startswith(prefix) for n in changed) for prefix in ['encoder.','decoder.ctc_decoder.','decoder.gtc_decoder.'])
    best_index=max(range(30),key=lambda i:val[i]['metrics']['accuracy']);best=torch.load(folder/'best.pth',map_location='cpu',weights_only=False)
    assert best['epoch']==best_index+1 and best['global_step']==val[best_index]['step'] and done['last']==val[-1]['metrics']
    dev={f"{s}/{r['index']:09d}":r for s,r in OfficialPairs('dev').items}
    a=predictions(folder,'last',val[-1]['metrics'],dev);b=predictions(folder,'best',val[best_index]['metrics'],dev)
    save(OUT/f'audit-{code}-seed{seed}.json',dict(status='passed',code=code,seed=seed,config_and_sources_checked=True,primary_stream_equal_same_seed_S1=True,epochs=30,steps=3900,optimizer_tensors=203,encoder_ctc_sgm_updated=True,finite_positive_sampled_gradients=390,learning_rates_match_official=True,teacher_absent_kd_zero=True,auxiliary_exposures=counts,prefix=dict(reference=prefix_code,epochs=prefix_epochs,validation_and_sampled_training_metrics_exact=True),known_ctc_infeasible_train_ids=sorted(bad),data_audit_sha256=sha(ROOT/'reproduction/results/textzoom/staged-aux-repeat/data-and-ctc-audit.json'),last=a,best=b,best_epoch=best_index+1,checkpoint_sha256={k:sha(folder/(k+'.pth')) for k in ['last','best']},test_inference=False))
    print('ENDPOINT_AUDIT',code,seed,'passed; identical prefix',prefix_code,prefix_epochs,flush=True)

if __name__=='__main__':
    audit('Domain-L',42,None)
    for code,seed,course in JOBS:audit(code,seed,course)
