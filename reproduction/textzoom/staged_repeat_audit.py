"""Read-only CPU audits around immutable StageAux training; no optimizer updates to checkpoints."""
import argparse,math
import numpy as np
import torch
from rapidfuzz.distance import Levenshtein
from reproduction.textzoom.staged_repeat import ROOT,OUT,RUN,read,save,guard,sha
from reproduction.textzoom.data import normalize,image
from reproduction.textzoom.aligned.components import official_components,optimizer_for,OfficialPairs


def data_audit():
    guard();meta=read(ROOT/'reproduction/results/textzoom/data-audit.json');groups={k:{} for k in ['train','dev','test']}
    for split,items in meta['splits'].items():
        for row in items:
            part='test' if split.startswith('test/') else row['partition']
            if part in groups:groups[part][f"{split}/{row['index']:09d}"]=row
    assert len(groups['train'])==16522 and len(groups['dev'])==837
    assert not (groups['train'].keys() & groups['dev'].keys())
    hashes={k:{h for r in v.values() for h in r['pair_hashes']} for k,v in groups.items()}
    assert not hashes['train']&hashes['dev'] and not hashes['train']&hashes['test'] and not hashes['dev']&hashes['test']
    model,_,_,cfg=official_components();model.eval();shapes={};infeasible={};time_steps={}
    for partition in ['train','dev']:
        dataset=OfficialPairs(partition,augment=False);bad=[]
        for split,row in dataset.items:
            im=image(split,row['index'],'lr');ratio=max(1,min(12,round(im.width/im.height)))
            tensor=dataset.resizer.resize_norm_img({'image':im},ratio,padding=False)['image'];shape=tuple(tensor.shape[-2:])
            if shape not in shapes:
                with torch.inference_mode():output=model(torch.zeros(1,3,*shape))
                shapes[shape]=int(output.shape[1])
            encoded=dataset.encoder({'label':row['word']});length=int(encoded['ctc_length']);labels=encoded['ctc_label'][:length]
            required=length+int(np.sum(labels[1:]==labels[:-1]));t=shapes[shape]
            time_steps[str(shape)]=t
            if required>t:bad.append(dict(sample_id=f"{split}/{row['index']:09d}",shape=list(shape),available_steps=t,required_steps=required))
        infeasible[partition]=bad
    assert not infeasible['dev'];assert cfg['Loss']['ctc_loss']['name']=='CTCLoss' if 'ctc_loss' in cfg['Loss'] else True
    save(OUT/'data-and-ctc-audit.json',dict(status='passed',counts={k:len(v) for k,v in groups.items()},ids_disjoint=True,raw_image_hashes_disjoint=True,data_sha256=sha(ROOT/'reproduction/results/textzoom/data-audit.json'),time_steps_by_shape=time_steps,infeasible=infeasible,policy='Preserve official zero_infinity=True and SGM supervision; record known infeasible labels, do not drop or resize samples',test_images_inferred=False,limits='Exact split/hash isolation; scene-level near-duplicates and pretraining overlap not newly resolved. Geometry matches fixed MSR buckets; actual epoch infeasible IDs checked per run.'))
    print('DATA_CTC_AUDIT',len(infeasible['train']),'known train infeasible targets; no development infeasible targets',flush=True)


def predictions(folder,kind,expected,dev):
    path=folder/f'{kind}-dev-predictions.jsonl';rows=[__import__('json').loads(s) for s in path.read_text().splitlines()];assert len(rows)==837
    cases={r['sample_id']:r for r in rows};assert len(cases)==837 and cases.keys()==dev.keys()
    errors=chars=correct=0
    for key,r in cases.items():
        assert r['ground_truth']==dev[key]['word'] and r['view']=='lr'
        p,g=normalize(r['prediction']),normalize(r['ground_truth']);edits=Levenshtein.distance(g,p)
        assert r['edits']==edits and r['correct']==(g==p)
        errors+=edits;chars+=len(g);correct+=g==p
    assert chars==4303 and errors==expected['character_errors']
    assert abs(correct/837-expected['accuracy'])<1e-12 and abs(errors/chars-expected['cer'])<1e-12
    return dict(samples=837,correct=correct,character_errors=errors,characters=chars,sha256=sha(path))


def audit_run(code,seed):
    guard();folder=RUN/f'{code}-seed{seed}';cfg=read(folder/'config.json');pilot=read(RUN/f'{code}-seed42/config.json');expected=pilot|dict(seed=seed,output=str(folder))
    assert cfg==expected,'Config differs beyond seed/output'
    done=read(folder/'completed.json');assert done['epochs']==30 and done['global_step']==3900 and done['primary_real_lr_samples']==495660
    assert not done['smoke'] and done['supervised_views']==991320 and done['primary_weighted_steps']==done['auxiliary_weighted_steps']==1950
    assert done['inference_parameters']==5128255 and done['student_updated'];assert done['teacher_unchanged']==(True if code=='StageAux-S2' else None)
    records=[__import__('json').loads(s) for s in (folder/'events.jsonl').read_text().splitlines()];epochs=[r for r in records if r['event']=='transfer_epoch'];vals=[r for r in records if r['event']=='validation'];train=[r for r in records if r['event']=='train']
    assert len(epochs)==len(vals)==30 and len(train)==390 and [r['step'] for r in train]==list(range(10,3901,10))
    assert [r['step'] for r in epochs]==[130*i for i in range(1,31)]
    assert [r['auxiliary_domain'] for r in epochs]==['HR']*10+['MR']*10+['LR']*10
    expected_bad={r['sample_id'] for r in read(OUT/'data-and-ctc-audit.json')['infeasible']['train']}
    assert all(set(r['infeasible_ids'])==expected_bad for r in epochs)
    assert all(r['samples']==r['primary_real_lr_samples']==16522 and r['primary_weight_sum']==r['auxiliary_weight_sum']==8261 for r in epochs)
    assert all(r['auxiliary_input_sha256']==r['augmented_input_sha256'] for r in epochs[20:])
    refcode='Domain-HK' if code=='StageAux-S2' else 'Domain-H';ref=ROOT/f'reproduction/runs/textzoom-domain/{refcode}-seed{seed}';reference=[__import__('json').loads(s) for s in (ref/'events.jsonl').read_text().splitlines()];re=[r for r in reference if r['event']=='transfer_epoch'];rv=[r for r in reference if r['event']=='validation'];rt=[r for r in reference if r['event']=='train']
    assert [(r['sample_order_sha256'],r['augmented_input_sha256']) for r in epochs]==[(r['sample_order_sha256'],r['augmented_input_sha256']) for r in re]
    assert [r['metrics'] for r in vals[:10]]==[r['metrics'] for r in rv[:10]]
    assert [(r['step'],r['kd_coefficient']) for r in train]==[(r['step'],r['kd_coefficient']) for r in rt]
    assert all(math.isfinite(r['grad_norm']) and r['grad_norm']>0 for r in train)
    if code=='StageAux-S2':assert all(r['kd_loss']>0 for r in train)
    model,_,_,modelcfg=official_components();opt,scheduler=optimizer_for(model,modelcfg,30,130);lr={}
    for step in range(1,3901):opt.step();scheduler.step();lr[step]=opt.param_groups[0]['lr']
    assert all(abs(r['lr']-lr[r['step']])<1e-14 for r in train)
    last=torch.load(folder/'last.pth',map_location='cpu',weights_only=False);assert last['epoch']==30 and last['global_step']==3900 and last['config']==cfg
    states=last['optimizer']['state'];assert len(states)==203 and all(float(v['step'])==3900 for v in states.values())
    assert all(torch.isfinite(v[k]).all() for v in states.values() for k in ['exp_avg','exp_avg_sq'])
    assert last['scheduler']['last_epoch']==3900 and abs(last['optimizer']['param_groups'][0]['lr']-lr[3900])<1e-14
    initial=model.state_dict();assert initial.keys()==last['state_dict'].keys() and all(torch.isfinite(v).all() for v in last['state_dict'].values())
    changed=[name for name,p in model.named_parameters() if not torch.equal(initial[name],last['state_dict'][name])]
    assert any(n.startswith('encoder.') for n in changed) and any(n.startswith('decoder.ctc_decoder.') for n in changed) and any(n.startswith('decoder.gtc_decoder.') for n in changed)
    dev={f"{split}/{r['index']:09d}":r for split,r in OfficialPairs('dev').items}
    last_metrics=predictions(folder,'last',vals[-1]['metrics'],dev);assert vals[-1]['metrics']==done['last']
    best_index=max(range(30),key=lambda i:vals[i]['metrics']['accuracy']);best=torch.load(folder/'best.pth',map_location='cpu',weights_only=False)
    assert best['epoch']==best_index+1 and best['global_step']==vals[best_index]['step'] and best['best_dev_accuracy']==vals[best_index]['metrics']['accuracy']
    best_metrics=predictions(folder,'best',vals[best_index]['metrics'],dev)
    save(OUT/f'audit-{code}-seed{seed}.json',dict(status='passed',code=code,seed=seed,configuration_and_sources_unchanged=True,epochs=30,steps=3900,optimizer_parameter_tensors=len(states),all_optimizer_steps_3900=True,changed_parameter_tensors=len(changed),gradient_evidence='Frozen entry checks nonfinite gradients at every step; 390 sampled preclip norms positive/finite; all203 optimizer states finite at step3900; encoder/CTC/SGM parameters updated. No claim raw per-step gradient tensors were stored.',teacher_frozen=done['teacher_unchanged'],teacher_evidence='Frozen trainer requires_grad_(False), no_grad forward, no teacher optimizer; final state digest equal initial and all teacher.grad None; original teacher checkpoint protected by SHA256.',learning_rates_match_official=True,final_lr=lr[3900],ctc_time_steps_checked=True,known_infeasible_train_ids=sorted(expected_bad),same_seed_data_and_augmentation_equal_H_HK=True,first10_epoch_metrics_equal_H_HK=True,last=last_metrics,best=best_metrics,best_epoch=best_index+1,checkpoint_sha256={kind:sha(folder/(kind+'.pth')) for kind in ['last','best']},test_inference=False))
    print('RUN_AUDIT',code,seed,'passed',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',action='store_true');p.add_argument('--code');p.add_argument('--seed',type=int);a=p.parse_args()
    if a.data:data_audit()
    else:audit_run(a.code,a.seed)
if __name__=='__main__':main()
